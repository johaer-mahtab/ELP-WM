"""Latent transition world-model predictor `P_phi` with zero-leakage routing.

Pipeline role:
- `sinusoidal_frame_pe` provides parameter-free temporal embeddings for
  arbitrary tracklet lengths `T >= 1`.
- `LatentPredictor` (`W_in -> 4-layer SDPA Transformer -> norm -> W_out`)
  serves three pathways:
  1. `forward_masked`: training WM prediction (`L_WM`) with target tokens
     physically omitted from `W_in` and blocked from context-to-query attention.
  2. `forward_lofo`: batched Leave-One-Frame-Out (`T` slices) physically
     omitting frame `t` from `H_{!=t}` for zero-leakage VoE surprise.
  3. `forward_temporal_baseline`: unmasked `5*T` baseline for `B1`/`A1`.
  4. `forward_xview`: cross-view static-state prediction (`q_xview + e_part_p`)
     from full clip context `H_ctx` with zero context-to-query leakage.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def sinusoidal_frame_pe(frame_indices: Tensor, dim: int) -> Tensor:
    """Compute parameter-free sinusoidal positional encodings for frame indices.

    Inputs:
    - frame_indices: Integer or float tensor of arbitrary shape `[...]`.
    - dim: Embedding dimension `d_p`.

    Outputs:
    - Float32 tensor of shape `[..., dim]`.
    """
    half = dim // 2
    if half > 0:
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=frame_indices.device, dtype=torch.float32)
            / half
        )
        angles = frame_indices.float().unsqueeze(-1) * freqs
        pe = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
    else:
        pe = frame_indices.float().new_zeros((*frame_indices.shape, 0))
    if dim % 2 == 1:
        pe = F.pad(pe, (0, 1))
    return pe


class _PredictorAttention(nn.Module):
    """Multi-head SDPA attention supporting optional boolean attention masks."""

    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"pred_dim {dim} must be divisible by num_heads {num_heads}.")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: Tensor, attn_mask: Tensor | None = None) -> Tensor:
        bsz, seq_len, dim = x.shape
        qkv = self.qkv(x).reshape(bsz, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0)
        return self.proj(out.transpose(1, 2).reshape(bsz, seq_len, dim))


class _PredictorBlock(nn.Module):
    """Pre-LN Transformer block with GELU MLP for latent prediction."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float) -> None:
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.norm1 = nn.LayerNorm(dim)
        self.attn = _PredictorAttention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x: Tensor, attn_mask: Tensor | None = None) -> Tensor:
        x = x + self.attn(self.norm1(x), attn_mask=attn_mask)
        x = x + self.mlp(self.norm2(x))
        return x


class LatentPredictor(nn.Module):
    """4-layer entity-local latent world-model predictor `P_phi`.

    Inputs:
    - u: `[B, T, M, D]` entity-local token sequence (`M=5`, `D=768`).

    Outputs:
    - Predicted entity tokens `[B, T, M, D]` from masked, LOFO, or baseline modes.
    """

    def __init__(
        self,
        embed_dim: int = 768,
        pred_dim: int = 384,
        depth: int = 4,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        num_tokens_per_frame: int = 5,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.pred_dim = pred_dim
        self.num_tokens_per_frame = num_tokens_per_frame

        self.w_in = nn.Linear(embed_dim, pred_dim)
        self.blocks = nn.ModuleList(
            [_PredictorBlock(pred_dim, num_heads, mlp_ratio) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(pred_dim)
        self.w_out = nn.Linear(pred_dim, embed_dim)
        self.q_mask = nn.Parameter(torch.zeros(1, 1, pred_dim))
        self.q_xview = nn.Parameter(torch.zeros(1, 1, pred_dim))
        self.e_part_p = nn.Parameter(torch.zeros(1, num_tokens_per_frame, pred_dim))
        nn.init.trunc_normal_(self.q_mask, std=0.02)
        nn.init.trunc_normal_(self.q_xview, std=0.02)
        nn.init.trunc_normal_(self.e_part_p, std=0.02)

    def _run_blocks(self, seq: Tensor, attn_mask: Tensor | None = None) -> Tensor:
        for blk in self.blocks:
            seq = blk(seq, attn_mask=attn_mask)
        return self.norm(seq)

    def forward_masked(
        self, u: Tensor, context_mask: Tensor, target_mask: Tensor
    ) -> Tensor:
        """Predict masked targets with zero target input or attention leakage."""
        bsz, seq_len, n_tok, _ = u.shape
        ctx_flat = context_mask.bool().reshape(bsz, seq_len * n_tok)
        tgt_flat = target_mask.bool().reshape(bsz, seq_len * n_tok)
        if (ctx_flat & tgt_flat).any():
            raise ValueError("context_mask and target_mask must be disjoint.")

        max_tgt = int(tgt_flat.sum(dim=1).max().item())
        if max_tgt == 0:
            return torch.zeros_like(u)
        max_ctx = int(ctx_flat.sum(dim=1).max().item())

        u_flat = u.reshape(bsz, seq_len * n_tok, self.embed_dim)
        if max_ctx > 0:
            b_ctx, pos_ctx = ctx_flat.nonzero(as_tuple=True)
            slot_ctx = (ctx_flat.long().cumsum(dim=1) - 1)[b_ctx, pos_ctx]
            h_ctx_vals = self.w_in(u_flat[ctx_flat])
            pe_ctx = sinusoidal_frame_pe(pos_ctx // n_tok, self.pred_dim).to(h_ctx_vals.dtype)
            h_c = h_ctx_vals.new_zeros((bsz, max_ctx, self.pred_dim))
            h_c[b_ctx, slot_ctx] = h_ctx_vals + pe_ctx
            ctx_valid = torch.zeros((bsz, max_ctx), device=u.device, dtype=torch.bool)
            ctx_valid[b_ctx, slot_ctx] = True
            seq_dtype = h_ctx_vals.dtype
        else:
            h_c = u.new_zeros((bsz, 0, self.pred_dim))
            ctx_valid = torch.zeros((bsz, 0), device=u.device, dtype=torch.bool)
            seq_dtype = self.w_in.weight.dtype

        b_tgt, pos_tgt = tgt_flat.nonzero(as_tuple=True)
        slot_tgt = (tgt_flat.long().cumsum(dim=1) - 1)[b_tgt, pos_tgt]
        pe_tgt = sinusoidal_frame_pe(pos_tgt // n_tok, self.pred_dim).to(self.q_mask.dtype)
        q_vals = (self.q_mask.squeeze(0).squeeze(0) + self.e_part_p[0, pos_tgt % n_tok] + pe_tgt).to(seq_dtype)
        q_m = u.new_zeros((bsz, max_tgt, self.pred_dim), dtype=seq_dtype)
        q_m[b_tgt, slot_tgt] = q_vals
        tgt_valid = torch.zeros((bsz, max_tgt), device=u.device, dtype=torch.bool)
        tgt_valid[b_tgt, slot_tgt] = True

        seq = torch.cat([h_c, q_m], dim=1)
        valid = torch.cat([ctx_valid, tgt_valid], dim=1)
        l_tot = max_ctx + max_tgt
        role_ok = torch.ones((1, 1, l_tot, l_tot), device=u.device, dtype=torch.bool)
        if max_ctx > 0:
            role_ok[:, :, :max_ctx, max_ctx:] = False
        diag = torch.eye(l_tot, device=u.device, dtype=torch.bool)[None, None, :, :]
        attn_mask = (valid[:, None, :, None] & valid[:, None, None, :] & role_ok) | (
            ~valid[:, None, :, None] & diag
        )

        out = self._run_blocks(seq, attn_mask=attn_mask)
        pred_vals = self.w_out(out[:, max_ctx:][b_tgt, slot_tgt])
        grid = u.new_zeros((bsz, seq_len * n_tok, self.embed_dim), dtype=pred_vals.dtype)
        grid[b_tgt, pos_tgt] = pred_vals
        return grid.reshape(bsz, seq_len, n_tok, self.embed_dim)

    def forward_lofo(self, u: Tensor) -> Tensor:
        """Run `T` parallel Leave-One-Frame-Out slices (`T >= 2`) with zero leakage."""
        bsz, seq_len, n_tok, _ = u.shape
        if seq_len < 2:
            raise ValueError(f"forward_lofo requires T >= 2, got T={seq_len}.")

        t_idx = torch.arange(seq_len, device=u.device)
        pe = sinusoidal_frame_pe(t_idx, self.pred_dim).to(self.q_mask.dtype)  # [T, d_p]

        # Build T context slices where slice t physically excludes frame t.
        leave_idx = torch.stack(
            [torch.cat([t_idx[:t], t_idx[t + 1 :]]) for t in range(seq_len)], dim=0
        )  # [T, T-1]
        u_ctx = u[:, leave_idx]  # [B, T, T-1, M, D]
        pe_ctx = pe[leave_idx].unsqueeze(0).unsqueeze(3).to(u.dtype)  # [1, T, T-1, 1, d_p]
        h_ctx = (self.w_in(u_ctx) + pe_ctx).reshape(bsz * seq_len, (seq_len - 1) * n_tok, self.pred_dim)

        q_t = (self.q_mask + self.e_part_p + pe.unsqueeze(1)).to(h_ctx.dtype)  # [1, T, M, d_p]
        q_t = q_t.expand(bsz, -1, -1, -1).reshape(bsz * seq_len, n_tok, self.pred_dim)

        l_ctx = (seq_len - 1) * n_tok
        l_tot = seq_len * n_tok
        attn_mask = torch.ones((1, 1, l_tot, l_tot), device=u.device, dtype=torch.bool)
        attn_mask[:, :, :l_ctx, l_ctx:] = False

        seq = torch.cat([h_ctx, q_t], dim=1)
        out = self._run_blocks(seq, attn_mask=attn_mask)[:, l_ctx:]
        return self.w_out(out).reshape(bsz, seq_len, n_tok, self.embed_dim)

    def forward_temporal_baseline(self, u: Tensor) -> Tensor:
        """Unmasked `5*T` temporal Transformer forward for B1/A1 capacity baselines."""
        bsz, seq_len, n_tok, _ = u.shape
        pe = sinusoidal_frame_pe(torch.arange(seq_len, device=u.device), self.pred_dim)
        h = self.w_in(u)
        h = (h + pe.to(h.dtype)[None, :, None, :]).reshape(bsz, seq_len * n_tok, self.pred_dim)
        out = self._run_blocks(h, attn_mask=None)
        return self.w_out(out).reshape(bsz, seq_len, n_tok, self.embed_dim)

    def forward_xview(self, u: Tensor) -> Tensor:
        """Predict cross-view static-state tokens `[B, M, D]` from clip `u` `[B, T, M, D]`."""
        bsz, seq_len, n_tok, _ = u.shape
        pe_ctx = sinusoidal_frame_pe(torch.arange(seq_len, device=u.device), self.pred_dim).to(u.dtype)
        h_ctx = (self.w_in(u) + pe_ctx[None, :, None, :]).reshape(bsz, seq_len * n_tok, self.pred_dim)
        q_xv = (self.q_xview + self.e_part_p).to(h_ctx.dtype).expand(bsz, -1, -1)

        l_ctx = seq_len * n_tok
        l_tot = l_ctx + n_tok
        attn_mask = torch.ones((1, 1, l_tot, l_tot), device=u.device, dtype=torch.bool)
        attn_mask[:, :, :l_ctx, l_ctx:] = False

        out = self._run_blocks(torch.cat([h_ctx, q_xv], dim=1), attn_mask=attn_mask)[:, l_ctx:]
        return self.w_out(out)
