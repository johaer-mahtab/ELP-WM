"""Per-split reliability diagnostics and r_min sweep for ELP-WM evaluation.

Inputs:
    - Evaluated `ELPWMModel`, query/gallery `TrackletRecord` lists, and eval config.
Outputs:
    - JSON-serializable dict with part reliability percentiles, weighted vs.
      uniform/global/parts-only ablation metrics, counterfactual `r_min` sweep,
      and Rank-1 error breakdown.
Pipeline role:
    Runs single-pass feature extraction once per split and decomposes global
    vs. part-reliability contributions without modifying model weights.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

from src.datasets import TrackletRecord
from src.engine.evaluator import extract_dataset_features
from src.retrieval import compute_similarity_matrix, evaluate_reid, split_and_normalize_blocks

PART_ZONES: tuple[str, ...] = ("head_shoulders", "upper_torso", "lower_torso", "legs")

__all__ = ["PART_ZONES", "diagnose_split_reliability"]


def _summarize_reliabilities(rel: Tensor | None) -> dict[str, dict[str, float]]:
    if rel is None or rel.numel() == 0:
        return {}
    arr = rel.detach().cpu().numpy().astype(np.float64, copy=False)
    stats: dict[str, dict[str, float]] = {}
    for idx, zone in enumerate(PART_ZONES[: arr.shape[1]]):
        col = arr[:, idx]
        stats[zone] = {
            "mean": float(col.mean()),
            "std": float(col.std(ddof=0)),
            "min": float(col.min()),
            "p10": float(np.percentile(col, 10)),
            "p50": float(np.percentile(col, 50)),
            "p90": float(np.percentile(col, 90)),
            "max": float(col.max()),
        }
    return stats


def _eval_sim(sim: Tensor, q_data: dict[str, Any], g_data: dict[str, Any]) -> dict[str, Any]:
    return evaluate_reid(
        sim, q_data["pids"], q_data["camids"],
        g_data["pids"], g_data["camids"], g_data["is_junk"],
    )


def _compute_parts_only_similarity(
    q_fp: Tensor, g_fp: Tensor, q_rel: Tensor | None, g_rel: Tensor | None, chunk_size: int = 256,
) -> Tensor:
    n_q, num_parts, part_dim = q_fp.shape
    n_g = g_fp.shape[0]
    sim = torch.empty((n_q, n_g), dtype=torch.float32, device=q_fp.device)
    if n_q == 0 or n_g == 0:
        return sim
    q_r = torch.ones((n_q, num_parts), dtype=torch.float32, device=q_fp.device) if q_rel is None else q_rel.float().clamp(min=0.0).to(q_fp.device)
    g_r = torch.ones((n_g, num_parts), dtype=torch.float32, device=q_fp.device) if g_rel is None else g_rel.float().clamp(min=0.0).to(q_fp.device)
    u_q, u_g = torch.sqrt(q_r), torch.sqrt(g_r)
    q_w = (q_fp * u_q.unsqueeze(-1)).reshape(n_q, num_parts * part_dim)
    g_w = (g_fp * u_g.unsqueeze(-1)).reshape(n_g, num_parts * part_dim)
    for start in range(0, n_q, chunk_size):
        end = min(start + chunk_size, n_q)
        part_num = q_w[start:end] @ g_w.t()
        part_den = (u_q[start:end] @ u_g.t()).clamp(min=1e-12)
        sim[start:end] = part_num / part_den
    return sim


def _remap_reliability(rel: Tensor | None, r_min_orig: float, r_min_new: float) -> Tensor | None:
    if rel is None:
        return None
    sig_mean = ((rel.float() - r_min_orig) / max(1.0 - r_min_orig, 1e-6)).clamp(0.0, 1.0)
    return float(r_min_new) + (1.0 - float(r_min_new)) * sig_mean


def _build_error_summary(sim: Tensor, q_data: dict[str, Any], g_data: dict[str, Any]) -> dict[str, Any]:
    sim_arr = sim.detach().cpu().numpy().astype(np.float64, copy=False)
    q_pids = q_data["pids"].detach().cpu().numpy().astype(np.int64, copy=False)
    q_cams = q_data["camids"].detach().cpu().numpy().astype(np.int64, copy=False)
    g_pids = g_data["pids"].detach().cpu().numpy().astype(np.int64, copy=False)
    g_cams = g_data["camids"].detach().cpu().numpy().astype(np.int64, copy=False)
    base_junk = g_data["is_junk"].detach().cpu().numpy().astype(bool, copy=False) | (g_pids < 0)
    q_rel = q_data["reliabilities"]

    misses: list[dict[str, Any]] = []
    errors_in_top5 = 0
    errors_in_top10 = 0
    for q_idx in range(q_pids.shape[0]):
        q_pid, q_cam = int(q_pids[q_idx]), int(q_cams[q_idx])
        keep = ~(base_junk | ((g_pids == q_pid) & (g_cams == q_cam)))
        if not np.any(keep):
            continue
        order = np.argsort(-sim_arr[q_idx, keep], kind="mergesort")
        pos = np.flatnonzero(g_pids[keep][order] == q_pid)
        if pos.size == 0:
            continue
        true_rank = int(pos[0]) + 1
        if true_rank > 1:
            errors_in_top5 += int(true_rank <= 5)
            errors_in_top10 += int(true_rank <= 10)
            misses.append({
                "pid": q_pid,
                "true_rank": true_rank,
                "q_r_s": [float(v) for v in q_rel[q_idx].tolist()] if q_rel is not None else None,
            })
    misses.sort(key=lambda item: (-item["true_rank"], item["pid"]))
    return {
        "num_rank1_errors": len(misses),
        "errors_in_top5": errors_in_top5,
        "errors_in_top10": errors_in_top10,
        "worst_queries": misses[:10],
    }


def diagnose_split_reliability(
    model: nn.Module,
    query_records: Sequence[TrackletRecord],
    gallery_records: Sequence[TrackletRecord],
    device: torch.device,
    t_chunk: int = 8,
    eval_mode: str = "strided",
    t_eval: int = 8,
    batch_size: int = 32,
    num_workers: int = 0,
    flip_tta: bool = False,
    r_min_sweep: Sequence[float] = (0.05, 0.25, 0.5),
) -> dict[str, Any]:
    """Run single-extraction reliability decomposition and r_min sweep on one split."""
    kw = dict(
        device=device, t_chunk=t_chunk, eval_mode=eval_mode, t_eval=t_eval,
        batch_size=batch_size, num_workers=num_workers, flip_tta=flip_tta,
    )
    q_data = extract_dataset_features(model, query_records, **kw)
    g_data = extract_dataset_features(model, gallery_records, **kw)

    head, spec = getattr(model, "head", None), getattr(model, "spec", None)
    global_dim = int(getattr(head, "embed_dim", 768))
    part_dim = int(getattr(head, "part_dim", 256))
    num_parts = int(getattr(head, "num_parts", getattr(model, "num_parts", 4)))
    q_feats, g_feats = q_data["feats"], g_data["feats"]
    q_rel, g_rel = q_data["reliabilities"], g_data["reliabilities"]
    sim_kw = dict(global_dim=global_dim, part_dim=part_dim, num_parts=num_parts)

    weighted_sim = compute_similarity_matrix(q_feats, g_feats, q_rel=q_rel, g_rel=g_rel, **sim_kw)
    uniform_sim = compute_similarity_matrix(q_feats, g_feats, q_rel=None, g_rel=None, **sim_kw)
    global_sim = compute_similarity_matrix(q_feats[:, :global_dim], g_feats[:, :global_dim], **sim_kw)

    is_part = (
        getattr(spec, "head_mode", None) != "global"
        and q_feats.ndim == 2 and g_feats.ndim == 2
        and q_feats.shape[0] > 0 and g_feats.shape[0] > 0
        and q_feats.shape[1] == global_dim + num_parts * part_dim
    )
    if is_part:
        _, q_fp = split_and_normalize_blocks(q_feats, global_dim, part_dim, num_parts)
        _, g_fp = split_and_normalize_blocks(g_feats, global_dim, part_dim, num_parts)
        parts_weighted = _eval_sim(_compute_parts_only_similarity(q_fp, g_fp, q_rel, g_rel), q_data, g_data)
        parts_uniform = _eval_sim(_compute_parts_only_similarity(q_fp, g_fp, None, None), q_data, g_data)
    else:
        parts_weighted, parts_uniform = None, None

    r_min_orig = float(getattr(getattr(model, "voe_agg", None), "r_min", 0.5))
    sweep_out: dict[str, dict[str, float]] = {}
    for r_min_new in r_min_sweep:
        q_r_new = _remap_reliability(q_rel, r_min_orig, float(r_min_new))
        g_r_new = _remap_reliability(g_rel, r_min_orig, float(r_min_new))
        m_r = _eval_sim(compute_similarity_matrix(q_feats, g_feats, q_rel=q_r_new, g_rel=g_r_new, **sim_kw), q_data, g_data)
        sweep_out[str(r_min_new)] = {"mAP": m_r["mAP"], "rank1": m_r["rank1"], "rank5": m_r["rank5"]}

    return {
        "part_reliability_stats": {
            "query": _summarize_reliabilities(q_rel),
            "gallery": _summarize_reliabilities(g_rel),
        },
        "weighted_metrics": _eval_sim(weighted_sim, q_data, g_data),
        "uniform_metrics": _eval_sim(uniform_sim, q_data, g_data),
        "global_only_metrics": _eval_sim(global_sim, q_data, g_data),
        "parts_only_weighted_metrics": parts_weighted,
        "parts_only_uniform_metrics": parts_uniform,
        "r_min_sweep": sweep_out,
        "error_summary": _build_error_summary(weighted_sim, q_data, g_data),
    }
