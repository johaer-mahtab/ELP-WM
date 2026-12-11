"""Pairwise reliability-weighted block cosine matching for ELP-WM retrieval.

Pipeline role:
    Splits 1792-d post-BNNeck tracklet descriptors into 5 spatially separated
    blocks (global 768-d + 4 body parts of 256-d), L2-normalizes each block
    independently, and computes chunked query-to-gallery similarity matrices
    supporting both 768-d global baselines (B0) and 1792-d part-reliability
    weighted models (B0_part through A4_full and S1).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def split_and_normalize_blocks(
    feats: Tensor,
    global_dim: int = 768,
    part_dim: int = 256,
    num_parts: int = 4,
) -> tuple[Tensor, Tensor]:
    """Slice concatenated 1792-d features into global and part blocks and L2-normalize.

    Inputs:
        feats: Tensor of shape [N, global_dim + num_parts * part_dim].
        global_dim: Dimension of the global CLS block (default 768).
        part_dim: Dimension of each body-part block (default 256).
        num_parts: Number of horizontal body-part blocks (default 4).

    Outputs:
        Tuple (f0_norm, fp_norm):
          - f0_norm: FP32 L2-normalized global block [N, global_dim].
          - fp_norm: FP32 L2-normalized part blocks [N, num_parts, part_dim].

    Pipeline role:
        Ensures global and body-part subspaces are unit-normalized
        independently before pairwise reliability weighting.
    """
    expected_dim = global_dim + num_parts * part_dim
    if feats.ndim != 2 or feats.shape[1] != expected_dim:
        raise ValueError(
            f"Expected feats shape [N, {expected_dim}], got {tuple(feats.shape)}"
        )

    feats_f = feats.float()
    f0 = feats_f[:, :global_dim]
    fp = feats_f[:, global_dim:].reshape(feats_f.shape[0], num_parts, part_dim)

    f0_norm = F.normalize(f0, p=2, dim=-1, eps=1e-12)
    fp_norm = F.normalize(fp, p=2, dim=-1, eps=1e-12)
    return f0_norm, fp_norm


def compute_similarity_matrix(
    q_feats: Tensor,
    g_feats: Tensor,
    q_rel: Tensor | None = None,
    g_rel: Tensor | None = None,
    global_dim: int = 768,
    part_dim: int = 256,
    num_parts: int = 4,
    chunk_size: int = 256,
) -> Tensor:
    """Compute chunked query-gallery cosine similarity matrix in FP32.

    Inputs:
        q_feats: Query descriptors [N_q, D] (D=768 for B0, D=1792 for part models).
        g_feats: Gallery descriptors [N_g, D].
        q_rel: Optional query part reliabilities [N_q, num_parts] in [0, 1].
        g_rel: Optional gallery part reliabilities [N_g, num_parts] in [0, 1].
        global_dim: Global descriptor dimension (default 768).
        part_dim: Per-part descriptor dimension (default 256).
        num_parts: Number of body-part blocks (default 4).
        chunk_size: Number of queries processed per chunk to bound peak memory.

    Outputs:
        FP32 similarity matrix [N_q, N_g] on q_feats.device.

    Pipeline role:
        Implements Eq. sim(q, g) = 0.5*cos(f0_q, f0_g) +
        0.5*sum_s w_tilde_s(q, g)*cos(fs_q, fs_g) where
        w_tilde_s(q, g) = sqrt(r_sq * r_sg) / sum_j sqrt(r_jq * r_jg).
    """
    if q_feats.ndim != 2 or g_feats.ndim != 2:
        raise ValueError(
            f"q_feats and g_feats must be 2D, got {q_feats.ndim}D and {g_feats.ndim}D"
        )
    if q_feats.shape[1] != g_feats.shape[1]:
        raise ValueError(
            f"Feature dim mismatch: q={q_feats.shape[1]} vs g={g_feats.shape[1]}"
        )
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    n_q, feat_dim = q_feats.shape
    n_g = g_feats.shape[0]
    device = q_feats.device
    sim = torch.empty((n_q, n_g), dtype=torch.float32, device=device)
    if n_q == 0 or n_g == 0:
        return sim

    part_total_dim = global_dim + num_parts * part_dim
    if feat_dim == global_dim:
        q_norm = F.normalize(q_feats.float(), p=2, dim=-1, eps=1e-12)
        g_norm = F.normalize(g_feats.float().to(device), p=2, dim=-1, eps=1e-12)
        for start in range(0, n_q, chunk_size):
            end = min(start + chunk_size, n_q)
            sim[start:end] = q_norm[start:end] @ g_norm.t()
        return sim

    if feat_dim != part_total_dim:
        raise ValueError(
            f"Unsupported feature dim {feat_dim}; expected {global_dim} or {part_total_dim}"
        )

    q_f0, q_fp = split_and_normalize_blocks(q_feats, global_dim, part_dim, num_parts)
    g_f0, g_fp = split_and_normalize_blocks(
        g_feats.to(device), global_dim, part_dim, num_parts
    )

    q_rel_f = _prepare_reliability(q_rel, n_q, num_parts, device)
    g_rel_f = _prepare_reliability(g_rel, n_g, num_parts, device)

    u_q = torch.sqrt(q_rel_f)
    u_g = torch.sqrt(g_rel_f)

    q_parts_w = (q_fp * u_q.unsqueeze(-1)).reshape(n_q, num_parts * part_dim)
    g_parts_w = (g_fp * u_g.unsqueeze(-1)).reshape(n_g, num_parts * part_dim)

    for start in range(0, n_q, chunk_size):
        end = min(start + chunk_size, n_q)
        global_sim = q_f0[start:end] @ g_f0.t()
        part_num = q_parts_w[start:end] @ g_parts_w.t()
        part_den = (u_q[start:end] @ u_g.t()).clamp(min=1e-12)
        sim[start:end] = 0.5 * global_sim + 0.5 * (part_num / part_den)

    return sim


def _prepare_reliability(
    rel: Tensor | None,
    count: int,
    num_parts: int,
    device: torch.device,
) -> Tensor:
    if rel is None:
        return torch.ones((count, num_parts), dtype=torch.float32, device=device)
    rel_f = rel.float().to(device)
    if rel_f.shape != (count, num_parts):
        raise ValueError(
            f"Expected reliability shape ({count}, {num_parts}), got {tuple(rel_f.shape)}"
        )
    return torch.clamp(rel_f, min=0.0)
