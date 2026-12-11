"""PersistBench-inspired occlusion, distractor injection, and VoE stress tests.

Inputs:
    - Clean tracklet frame tensors `[T, C, H, W]` or `[B, T, C, H, W]`,
      MARS `0000` distractor frames, evaluation models, and optional anchor.
Outputs:
    - Corrupted clips & ground-truth masks, frame-level VoE surprise ROC-AUC,
      part-reliability occlusion correlation, and mAP / Rank-1 retention curves.
Pipeline role:
    Implements Section 6 of `experimental_plan.md` (Stress Tests 1-3 +
    Diagnostic Audit 4) on `B1`, `A2`, `A4_attn`, and `A4_full`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score
import torch
import torch.nn as nn
from torch import Tensor

from src.retrieval import compute_similarity_matrix, evaluate_reid


def _stripe_row_bounds(height: int, stripe: int, stride: int) -> tuple[int, int]:
    """Map 1-indexed body zone (1..4) to pixel row bounds [r0, r1) for height."""
    if stripe not in (1, 2, 3, 4):
        raise ValueError(f"Stripe index must be in 1..4, got {stripe}.")
    if stride == 12:
        fracs = ((0, 64), (64, 124), (124, 192), (192, 256))
    else:
        fracs = ((0, 64), (64, 128), (128, 192), (192, 256))
    b0, b1 = fracs[stripe - 1]
    r0 = int(round(b0 * height / 256.0))
    r1 = int(round(b1 * height / 256.0))
    return max(0, r0), min(height, r1)


def apply_mid_blackout(frames: Tensor, ratio: float) -> tuple[Tensor, Tensor]:
    """Zero out a contiguous block of middle frames and return (frames, mask)."""
    if not 0.0 <= ratio <= 1.0:
        raise ValueError(f"ratio must be in [0, 1], got {ratio}.")
    squeeze = frames.ndim == 4
    clip = frames.unsqueeze(0) if squeeze else frames
    if clip.ndim != 5:
        raise ValueError(f"Expected 4D or 5D frames tensor, got {frames.ndim}D.")

    bsz, t_len = clip.shape[:2]
    out = clip.clone()
    corrupt_mask = torch.zeros((bsz, t_len), dtype=torch.bool, device=clip.device)
    if ratio > 0.0 and t_len > 0:
        num_zero = max(1, min(t_len, int(round(t_len * ratio))))
        start = (t_len - num_zero) // 2
        out[:, start : start + num_zero] = 0.0
        corrupt_mask[:, start : start + num_zero] = True
    return (out.squeeze(0), corrupt_mask.squeeze(0)) if squeeze else (out, corrupt_mask)


def apply_persistent_stripe_occlusion(
    frames: Tensor,
    stripes: tuple[int, ...],
    frame_ratio: float = 0.5,
    stride: int = 12,
) -> Tensor:
    """Zero out specified body-part stripes (1..4) across `frame_ratio` frames."""
    if not 0.0 <= frame_ratio <= 1.0:
        raise ValueError(f"frame_ratio must be in [0, 1], got {frame_ratio}.")
    squeeze = frames.ndim == 4
    clip = frames.unsqueeze(0) if squeeze else frames
    if clip.ndim != 5:
        raise ValueError(f"Expected 4D or 5D frames tensor, got {frames.ndim}D.")

    t_len, _, height, _ = clip.shape[1:]
    out = clip.clone()
    if frame_ratio > 0.0 and t_len > 0 and stripes:
        num_occ = max(1, min(t_len, int(round(t_len * frame_ratio))))
        start = (t_len - num_occ) // 2
        for stripe in stripes:
            r0, r1 = _stripe_row_bounds(height, stripe, stride=stride)
            out[:, start : start + num_occ, :, r0:r1, :] = 0.0
    return out.squeeze(0) if squeeze else out


def _sample_indices(
    high: int, count: int, replace: bool, rng: Any
) -> list[int]:
    if rng is None:
        np_rng = np.random.default_rng()
    elif isinstance(rng, int):
        np_rng = np.random.default_rng(rng)
    elif isinstance(rng, torch.Generator):
        if replace:
            return torch.randint(0, high, (count,), generator=rng).tolist()
        return torch.randperm(high, generator=rng)[:count].tolist()
    elif isinstance(rng, np.random.Generator):
        np_rng = rng
    else:
        raise TypeError(f"Unsupported rng type: {type(rng)!r}")
    return np_rng.choice(high, size=count, replace=replace).tolist()


def inject_distractor_frames(
    frames: Tensor,
    distractor_frames: Tensor,
    k: int,
    rng: Any = None,
) -> tuple[Tensor, Tensor]:
    """Inject `k` distractor frames into each clip and return (frames, corrupt_mask)."""
    squeeze = frames.ndim == 4
    clip = frames.unsqueeze(0) if squeeze else frames
    if clip.ndim != 5:
        raise ValueError(f"Expected 4D or 5D frames tensor, got {frames.ndim}D.")
    bsz, t_len = clip.shape[:2]
    if k < 0 or k > t_len:
        raise ValueError(f"k={k} must satisfy 0 <= k <= T={t_len}.")

    if distractor_frames.ndim == 5:
        pool = distractor_frames.reshape(-1, *distractor_frames.shape[2:])
    elif distractor_frames.ndim == 4:
        pool = distractor_frames
    else:
        raise ValueError(
            f"Expected 4D or 5D distractor_frames, got {distractor_frames.ndim}D."
        )
    if pool.shape[0] == 0 and k > 0:
        raise ValueError("distractor_frames pool cannot be empty when k > 0.")

    out = clip.clone()
    corrupt_mask = torch.zeros((bsz, t_len), dtype=torch.bool, device=clip.device)
    if k > 0:
        pool_dev = pool.to(device=clip.device, dtype=clip.dtype)
        for b in range(bsz):
            t_idx = _sample_indices(t_len, k, replace=False, rng=rng)
            d_idx = _sample_indices(pool_dev.shape[0], k, replace=True, rng=rng)
            out[b, t_idx] = pool_dev[d_idx]
            corrupt_mask[b, t_idx] = True

    if squeeze:
        return out.squeeze(0), corrupt_mask.squeeze(0)
    return out, corrupt_mask


def compute_surprise_roc_auc(
    surprise_scores: Tensor, corrupt_mask: Tensor
) -> float:
    """Compute ROC-AUC of frame-level surprise scores predicting corrupt_mask."""
    scores = surprise_scores.detach().float().cpu().reshape(-1).numpy()
    labels = corrupt_mask.detach().bool().cpu().reshape(-1).numpy().astype(np.int64)
    if scores.shape[0] != labels.shape[0]:
        raise ValueError(
            f"Score length {scores.shape[0]} != mask length {labels.shape[0]}."
        )
    if np.unique(labels).size < 2:
        return 0.5
    return float(roc_auc_score(labels, scores))


def compute_reliability_occlusion_correlation(
    reliabilities: Tensor, occluded_mask: Tensor
) -> dict[str, float]:
    """Measure part-reliability drop and correlation against occluded body zones."""
    rel = reliabilities.detach().float().cpu().reshape(-1).numpy()
    occ = occluded_mask.detach().bool().cpu().reshape(-1).numpy()
    occ_mean = float(rel[occ].mean()) if occ.any() else 0.0
    clean_mean = float(rel[~occ].mean()) if (~occ).any() else 0.0
    occ_f = occ.astype(np.float64)
    if np.std(rel) < 1e-12 or np.std(occ_f) < 1e-12:
        corr = 0.0
    else:
        corr = float(np.corrcoef(occ_f, rel)[0, 1])
    return {
        "occluded_rel_mean": occ_mean,
        "clean_rel_mean": clean_mean,
        "reliability_drop": clean_mean - occ_mean,
        "pearson_corr": corr,
    }


def _eval_tensor_clips(
    model: nn.Module,
    q_frames: Tensor,
    g_frames: Tensor,
    q_pids: Tensor,
    q_camids: Tensor,
    g_pids: Tensor,
    g_camids: Tensor,
    device: torch.device,
    t_chunk: int = 8,
    eval_mode: str = "chunked",
) -> dict[str, Any]:
    """Extract descriptors from pre-loaded tensors and compute Re-ID metrics."""
    was_training = model.training
    model.eval()

    def _encode(clips: Tensor) -> tuple[Tensor, Tensor | None, Tensor | None]:
        feats, rels, surp = [], [], []
        with torch.no_grad():
            for i in range(clips.shape[0]):
                out = model.extract_tracklet(clips[i : i + 1].to(device), t_chunk=t_chunk, eval_mode=eval_mode)
                f = out["f_hat_id"].detach().float().cpu()
                feats.append(f.unsqueeze(0) if f.ndim == 1 else f)
                if out.get("r_s") is not None:
                    r = out["r_s"].detach().float().cpu()
                    rels.append(r.unsqueeze(0) if r.ndim == 1 else r)
                if out.get("e_tm") is not None:
                    e = out["e_tm"].detach().float().cpu()
                    surp.append(e.unsqueeze(0) if e.ndim == 2 else e)
        return (
            torch.cat(feats, dim=0),
            torch.cat(rels, dim=0) if rels else None,
            torch.cat(surp, dim=0) if surp else None,
        )

    q_f, q_r, q_e = _encode(q_frames)
    g_f, g_r, _ = _encode(g_frames)
    if was_training:
        model.train()
    head = getattr(model, "head", None)
    sim = compute_similarity_matrix(
        q_f,
        g_f,
        q_rel=q_r,
        g_rel=g_r,
        global_dim=int(getattr(head, "embed_dim", 768)),
        part_dim=int(getattr(head, "part_dim", 256)),
        num_parts=int(getattr(head, "num_parts", 4)),
    )
    metrics = evaluate_reid(sim, q_pids, q_camids, g_pids, g_camids)
    return {"metrics": metrics, "q_rel": q_r, "g_rel": g_r, "q_surprise": q_e}


def run_stress_suite(
    model: nn.Module,
    q_frames: Tensor,
    g_frames: Tensor,
    q_pids: Tensor,
    q_camids: Tensor,
    g_pids: Tensor,
    g_camids: Tensor,
    distractor_frames: Tensor | None,
    device: torch.device,
    stride: int = 12,
    t_chunk: int = 8,
    eval_mode: str = "chunked",
    seed: int = 42,
) -> dict[str, Any]:
    """Run PersistBench Stress Tests 1-3 and compute retention curves."""
    kw = dict(device=device, t_chunk=t_chunk, eval_mode=eval_mode)
    clean = _eval_tensor_clips(model, q_frames, g_frames, q_pids, q_camids, g_pids, g_camids, **kw)["metrics"]
    results: dict[str, Any] = {"clean": clean, "blackout": {}, "stripe": {}, "distractor": {}}
    base_map, base_r1 = max(clean["mAP"], 1e-8), max(clean["rank1"], 1e-8)

    def _with_ret(m: dict[str, Any]) -> dict[str, Any]:
        return {**m, "mAP_retention": m["mAP"] / base_map, "rank1_retention": m["rank1"] / base_r1}

    for ratio in (0.25, 0.50, 0.75):
        q_blk, _ = apply_mid_blackout(q_frames, ratio=ratio)
        res = _eval_tensor_clips(model, q_blk, g_frames, q_pids, q_camids, g_pids, g_camids, **kw)["metrics"]
        results["blackout"][str(ratio)] = _with_ret(res)

    q_occ = apply_persistent_stripe_occlusion(q_frames, (4,), 0.5, stride=stride)
    g_occ = apply_persistent_stripe_occlusion(g_frames, (1, 2), 0.5, stride=stride)
    disjoint = _eval_tensor_clips(model, q_occ, g_occ, q_pids, q_camids, g_pids, g_camids, **kw)
    stripe_metrics = _with_ret(disjoint["metrics"])
    if disjoint["q_rel"] is not None:
        occ_mask = torch.zeros_like(disjoint["q_rel"], dtype=torch.bool)
        occ_mask[:, 3] = True
        stripe_metrics["q_reliability_corr"] = compute_reliability_occlusion_correlation(
            disjoint["q_rel"], occ_mask
        )
    results["stripe"]["disjoint_q4_g12"] = stripe_metrics

    if distractor_frames is not None:
        rng = np.random.default_rng(seed)
        t_len = q_frames.shape[1]
        for k in (1, 2, 4):
            if k > t_len:
                continue
            q_inj, c_mask = inject_distractor_frames(q_frames, distractor_frames, k=k, rng=rng)
            out = _eval_tensor_clips(model, q_inj, g_frames, q_pids, q_camids, g_pids, g_camids, **kw)
            d_metrics = _with_ret(out["metrics"])
            if out["q_surprise"] is not None:
                d_metrics["surprise_roc_auc"] = compute_surprise_roc_auc(out["q_surprise"].mean(dim=-1), c_mask)
            results["distractor"][f"k={k}"] = d_metrics

    return results
