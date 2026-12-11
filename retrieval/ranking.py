"""Re-ID gallery filtering, mAP/CMC ranking, and multi-split aggregation.

Pipeline role:
    Evaluates query-gallery similarity matrices under standard Video Re-ID
    protocol (MARS, iLIDS-VID, LS-VID, PRID-2011, CCVID, MEVID):
      - Strictly removes junk tracklets (g_is_junk or pid < 0, e.g. MARS 00-1)
        and same-identity, same-camera gallery entries BEFORE ranking/scoring.
      - Retains MARS 0000 distractors (pid == 0) in the gallery.
      - Computes exact mAP and CMC Rank-1/5/10/20 metrics and aggregates
        mean/std statistics across multi-split benchmarks.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from numpy.typing import ArrayLike


def _to_numpy(arr: ArrayLike | torch.Tensor, dtype: Any) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        return arr.detach().cpu().numpy().astype(dtype, copy=False)
    return np.asarray(arr, dtype=dtype)


def evaluate_reid(
    sim_matrix: ArrayLike | torch.Tensor,
    q_pids: ArrayLike | torch.Tensor,
    q_camids: ArrayLike | torch.Tensor,
    g_pids: ArrayLike | torch.Tensor,
    g_camids: ArrayLike | torch.Tensor,
    g_is_junk: ArrayLike | torch.Tensor | None = None,
    max_rank: int = 20,
) -> dict[str, Any]:
    """Compute mAP and CMC metrics after standard Re-ID gallery exclusions.

    Inputs:
        sim_matrix: Similarity scores [N_q, N_g] (higher means more similar).
        q_pids: Query person IDs [N_q].
        q_camids: Query camera IDs [N_q].
        g_pids: Gallery person IDs [N_g] (0 for distractors, < 0 for junk).
        g_camids: Gallery camera IDs [N_g].
        g_is_junk: Optional boolean mask [N_g] explicitly flagging junk entries.
        max_rank: Maximum CMC rank to return (default 20).

    Outputs:
        Dict with keys:
          "mAP", "rank1", "rank5", "rank10", "rank20", "cmc", "num_valid_queries".

    Pipeline role:
        Canonical Re-ID metric evaluator shared across in-domain MARS,
        zero-shot benchmarks, and PersistBench stress tests.
    """
    if max_rank < 1:
        raise ValueError(f"max_rank must be >= 1, got {max_rank}")

    sim_arr = _to_numpy(sim_matrix, np.float64)
    q_pids_arr = _to_numpy(q_pids, np.int64).reshape(-1)
    q_camids_arr = _to_numpy(q_camids, np.int64).reshape(-1)
    g_pids_arr = _to_numpy(g_pids, np.int64).reshape(-1)
    g_camids_arr = _to_numpy(g_camids, np.int64).reshape(-1)

    n_q = q_pids_arr.shape[0]
    n_g = g_pids_arr.shape[0]
    if sim_arr.shape != (n_q, n_g):
        raise ValueError(f"sim_matrix shape {sim_arr.shape} != ({n_q}, {n_g})")
    if q_camids_arr.shape[0] != n_q or g_camids_arr.shape[0] != n_g:
        raise ValueError("PID and camera ID array lengths must match")

    if g_is_junk is None:
        junk_mask = np.zeros(n_g, dtype=bool)
    else:
        junk_mask = _to_numpy(g_is_junk, bool).reshape(-1)
        if junk_mask.shape[0] != n_g:
            raise ValueError(f"g_is_junk length {junk_mask.shape[0]} != {n_g}")

    base_junk = junk_mask | (g_pids_arr < 0)

    all_cmc: list[np.ndarray] = []
    all_ap: list[float] = []

    for q_idx in range(n_q):
        q_pid = int(q_pids_arr[q_idx])
        q_cam = int(q_camids_arr[q_idx])

        same_id_same_cam = (g_pids_arr == q_pid) & (g_camids_arr == q_cam)
        keep = ~(base_junk | same_id_same_cam)
        if not np.any(keep):
            continue

        valid_sims = sim_arr[q_idx, keep]
        valid_g_pids = g_pids_arr[keep]
        order = np.argsort(-valid_sims, kind="mergesort")
        orig_cmc = (valid_g_pids[order] == q_pid).astype(np.int64)

        num_rel = int(orig_cmc.sum())
        if num_rel == 0:
            continue

        cmc = orig_cmc.cumsum()
        cmc[cmc > 1] = 1
        if cmc.shape[0] < max_rank:
            cmc = np.pad(cmc, (0, max_rank - cmc.shape[0]), mode="edge")
        else:
            cmc = cmc[:max_rank]
        all_cmc.append(cmc.astype(np.float64))

        ranks = np.arange(1, orig_cmc.shape[0] + 1, dtype=np.float64)
        precisions = orig_cmc.cumsum().astype(np.float64) / ranks
        ap = float((precisions * orig_cmc).sum() / float(num_rel))
        all_ap.append(ap)

    num_valid = len(all_ap)
    if num_valid == 0:
        return {
            "mAP": 0.0,
            "rank1": 0.0,
            "rank5": 0.0,
            "rank10": 0.0,
            "rank20": 0.0,
            "cmc": [0.0] * max_rank,
            "num_valid_queries": 0,
        }

    mean_cmc = np.asarray(all_cmc, dtype=np.float64).mean(axis=0)
    return {
        "mAP": float(np.mean(all_ap)),
        "rank1": float(mean_cmc[0]),
        "rank5": float(mean_cmc[min(4, max_rank - 1)]),
        "rank10": float(mean_cmc[min(9, max_rank - 1)]),
        "rank20": float(mean_cmc[min(19, max_rank - 1)]),
        "cmc": [float(x) for x in mean_cmc],
        "num_valid_queries": num_valid,
    }


def aggregate_split_metrics(split_metrics: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute mean and std across evaluation splits (e.g. 10-split iLIDS-VID).

    Inputs:
        split_metrics: List of metric dicts emitted by evaluate_reid.

    Outputs:
        Dict containing `<metric>_mean` and `<metric>_std` for scalar metrics,
        `cmc_mean` / `cmc_std` lists if `cmc` is present, and `num_splits`.

    Pipeline role:
        Produces publication-ready mean +/- std summaries for multi-split
        benchmarks (iLIDS-VID, PRID-2011).
    """
    if not split_metrics:
        return {}

    result: dict[str, Any] = {"num_splits": len(split_metrics)}
    first = split_metrics[0]

    for key, val in first.items():
        if isinstance(val, (int, float, np.number)) and not isinstance(val, bool):
            vals = np.asarray([float(m[key]) for m in split_metrics], dtype=np.float64)
            result[f"{key}_mean"] = float(vals.mean())
            result[f"{key}_std"] = float(vals.std(ddof=0))
        elif isinstance(val, (list, tuple, np.ndarray)) and key == "cmc":
            arr = np.asarray([m[key] for m in split_metrics], dtype=np.float64)
            result["cmc_mean"] = [float(x) for x in arr.mean(axis=0)]
            result["cmc_std"] = [float(x) for x in arr.std(axis=0, ddof=0)]

    return result
