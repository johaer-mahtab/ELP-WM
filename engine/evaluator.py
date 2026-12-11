"""Dataset feature extraction, benchmark evaluation, and anchor retention audit.

Inputs:
    - Trained `ELPWMModel` (and optional `TruncatedFrozenAnchor`), benchmark names,
      data roots, or `TrackletRecord` lists / DataLoaders.
Outputs:
    - Extracted tracklet descriptors & part reliabilities, Re-ID metrics (mAP,
      CMC Rank-1/5/10/20, mean +/- std on multi-split sets), and `blocks.8`
      cosine similarity retention scores.
Pipeline role:
    Implements Section 2 of `experimental_plan.md` across MARS, iLIDS-VID,
    LS-VID, PRID-2011, CCVID, and MEVID, plus Diagnostic Audit 4 (`blocks.8`).
"""

from __future__ import annotations

import time
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.datasets import (
    EvalClipTransform,
    TrackletDataset,
    TrackletRecord,
    load_ccvid,
    load_ilids_vid,
    load_lsvid,
    load_mars_dataset,
    load_mevid,
    load_prid2011,
)
from src.retrieval import (
    aggregate_split_metrics,
    compute_similarity_matrix,
    evaluate_reid,
)


def _normalize_benchmark_name(name: str) -> str:
    return name.strip().lower().replace("-", "_")


def _to_device_frames(frames: torch.Tensor, device: torch.device) -> torch.Tensor:
    if frames.ndim == 4:
        frames = frames.unsqueeze(0)
    return frames.to(device, non_blocking=True)


def extract_dataset_features(
    model: nn.Module,
    records: Sequence[TrackletRecord],
    device: torch.device,
    t_chunk: int = 8,
    eval_mode: str = "chunked",
    t_eval: int = 8,
    batch_size: int = 32,
    transform: Any = None,
    num_workers: int = 0,
    flip_tta: bool = False,
) -> dict[str, Any]:
    """Extract tracklet descriptors `f_hat_id`, part reliabilities `r_s`, and IDs."""
    if not records:
        return {
            "feats": torch.empty((0, 0), dtype=torch.float32),
            "reliabilities": None,
            "pids": torch.empty((0,), dtype=torch.long),
            "camids": torch.empty((0,), dtype=torch.long),
            "is_junk": torch.empty((0,), dtype=torch.bool),
            "is_distractor": torch.empty((0,), dtype=torch.bool),
        }

    is_chunked = eval_mode in ("chunked", "strided", "tracklet_global")
    ds = TrackletDataset(
        records=records,
        seq_len=None if is_chunked else t_eval,
        transform=transform or EvalClipTransform(),
        training=False,
        eval_all_frames=is_chunked,
    )
    loader = DataLoader(
        ds,
        batch_size=1 if is_chunked else batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda" and num_workers > 0,
    )

    was_training = model.training
    model.eval()
    feats_list: list[torch.Tensor] = []
    rel_list: list[torch.Tensor] = []
    pids_list: list[torch.Tensor] = []
    camids_list: list[torch.Tensor] = []
    junk_list: list[torch.Tensor] = []
    dist_list: list[torch.Tensor] = []

    eval_amp = device.type == "cuda"
    eval_dtype = (
        torch.bfloat16 if (eval_amp and torch.cuda.is_bf16_supported()) else torch.float16
    )
    with torch.no_grad():
        for batch in loader:
            frames = _to_device_frames(batch["frames"], device)
            with torch.amp.autocast(device_type=device.type, dtype=eval_dtype, enabled=eval_amp):
                out = model.extract_tracklet(
                    frames, t_chunk=t_chunk, eval_mode=eval_mode,
                    **({"flip_tta": True} if flip_tta else {}),
                )
            f_hat = out["f_hat_id"].detach().float().cpu()
            if f_hat.ndim == 1:
                f_hat = f_hat.unsqueeze(0)
            feats_list.append(f_hat)

            r_s = out.get("r_s")
            if r_s is not None:
                r_cpu = r_s.detach().float().cpu()
                if r_cpu.ndim == 1:
                    r_cpu = r_cpu.unsqueeze(0)
                rel_list.append(r_cpu)

            pids_list.append(torch.as_tensor(batch["pid"], dtype=torch.long).reshape(-1))
            camids_list.append(torch.as_tensor(batch["camid"], dtype=torch.long).reshape(-1))
            junk_list.append(torch.as_tensor(batch["is_junk"], dtype=torch.bool).reshape(-1))
            dist_list.append(torch.as_tensor(batch["is_distractor"], dtype=torch.bool).reshape(-1))

    if was_training:
        model.train()

    return {
        "feats": torch.cat(feats_list, dim=0),
        "reliabilities": torch.cat(rel_list, dim=0) if rel_list else None,
        "pids": torch.cat(pids_list, dim=0),
        "camids": torch.cat(camids_list, dim=0),
        "is_junk": torch.cat(junk_list, dim=0),
        "is_distractor": torch.cat(dist_list, dim=0),
    }


def evaluate_split(
    model: nn.Module,
    query_records: Sequence[TrackletRecord],
    gallery_records: Sequence[TrackletRecord],
    device: torch.device,
    t_chunk: int = 8,
    eval_mode: str = "chunked",
    t_eval: int = 8,
    batch_size: int = 32,
    transform: Any = None,
    num_workers: int = 0,
    flip_tta: bool = False,
) -> dict[str, Any]:
    """Evaluate a single (query, gallery) split with gallery exclusion and mAP/CMC."""
    t0 = time.perf_counter()
    kw = dict(device=device, t_chunk=t_chunk, eval_mode=eval_mode, t_eval=t_eval, batch_size=batch_size, transform=transform, num_workers=num_workers, flip_tta=flip_tta)
    q_data = extract_dataset_features(model, query_records, **kw)
    g_data = extract_dataset_features(model, gallery_records, **kw)
    head = getattr(model, "head", None)
    sim = compute_similarity_matrix(
        q_feats=q_data["feats"],
        g_feats=g_data["feats"],
        q_rel=q_data["reliabilities"],
        g_rel=g_data["reliabilities"],
        global_dim=int(getattr(head, "embed_dim", 768)),
        part_dim=int(getattr(head, "part_dim", 256)),
        num_parts=int(getattr(head, "num_parts", 4)),
    )
    metrics = evaluate_reid(
        sim_matrix=sim, q_pids=q_data["pids"], q_camids=q_data["camids"],
        g_pids=g_data["pids"], g_camids=g_data["camids"], g_is_junk=g_data["is_junk"],
    )
    metrics["eval_time_sec"] = round(time.perf_counter() - t0, 3)
    return metrics


def _extract_splits(loaded: Any) -> list[tuple[Sequence[TrackletRecord], Sequence[TrackletRecord]]]:
    """Normalize dataset loader outputs into a list of (query, gallery) pairs."""
    if isinstance(loaded, dict):
        if "splits" in loaded:
            return [_extract_splits(s)[0] for s in loaded["splits"]]
        return [(loaded["query"], loaded["gallery"])]
    if isinstance(loaded, tuple) and len(loaded) == 2:
        return [(loaded[0], loaded[1])]
    if isinstance(loaded, list):
        return [_extract_splits(item)[0] for item in loaded]
    raise TypeError(f"Unsupported dataset split format: {type(loaded)!r}")


def evaluate_benchmark(
    model: nn.Module,
    benchmark_name: str,
    data_root: str,
    device: torch.device,
    t_chunk: int = 8,
    eval_mode: str = "chunked",
    t_eval: int = 8,
    batch_size: int = 32,
    num_workers: int = 0,
    flip_tta: bool = False,
) -> dict[str, Any]:
    """Load a named benchmark and run single- or multi-split Re-ID evaluation."""
    key = _normalize_benchmark_name(benchmark_name)
    loaders = {
        "mars": load_mars_dataset,
        "ilids_vid": load_ilids_vid,
        "lsvid": load_lsvid,
        "prid2011": load_prid2011,
        "ccvid": load_ccvid,
        "mevid": load_mevid,
    }
    if key not in loaders:
        raise ValueError(
            f"Unknown benchmark {benchmark_name!r}; expected one of {sorted(loaders)}."
        )

    loaded = loaders[key](data_root)
    splits = _extract_splits(loaded)
    split_results = [
        evaluate_split(
            model=model, query_records=q_recs, gallery_records=g_recs,
            device=device, t_chunk=t_chunk, eval_mode=eval_mode, t_eval=t_eval,
            batch_size=batch_size, num_workers=num_workers, flip_tta=flip_tta,
        )
        for q_recs, g_recs in splits
    ]
    if len(split_results) == 1:
        return {"benchmark": key, **split_results[0]}
    summary = aggregate_split_metrics(split_results)
    return {"benchmark": key, **summary, "splits": split_results}


def compute_anchor_retention(
    model: nn.Module,
    anchor: nn.Module,
    loader: Any,
    device: torch.device,
) -> dict[str, float]:
    """Diagnostic Audit 4: mean `blocks.8` cosine similarity between E_theta and E_f0."""
    was_training = model.training
    model.eval()
    anchor.eval()

    anchor_param = next(anchor.parameters(), None)
    anchor_dtype = anchor_param.dtype if anchor_param is not None else torch.float32

    cos_sum = 0.0
    token_count = 0
    num_batches = 0

    with torch.no_grad():
        for batch in loader:
            if isinstance(batch, dict):
                frames = batch.get("x_clean", batch.get("frames", batch.get("x_aug")))
                patch_valid = batch.get("patch_valid")
            else:
                frames = batch
                patch_valid = None
            frames = _to_device_frames(frames, device)
            out = model.forward_clip_eval(frames)
            z8 = out.get("z8")
            if z8 is None:
                raise KeyError("model.forward_clip_eval must return 'z8' for anchor audit.")
            z8_anc = anchor(frames.to(dtype=anchor_dtype))
            cos = F.cosine_similarity(z8.float(), z8_anc.float(), dim=-1)
            if patch_valid is not None:
                mask = patch_valid.to(device=device, dtype=torch.bool)
                cos_vals = cos[mask]
            else:
                cos_vals = cos.reshape(-1)
            if cos_vals.numel() > 0:
                cos_sum += float(cos_vals.sum().item())
                token_count += int(cos_vals.numel())
            num_batches += 1

    if was_training:
        model.train()

    mean_cos = cos_sum / float(token_count) if token_count > 0 else 0.0
    return {
        "blocks8_cosine_sim": mean_cos,
        "num_patches": float(token_count),
        "num_batches": float(num_batches),
    }
