"""Temporal cross-attention and cross-slot refiner for VoE tracklet aggregation.

Pipeline role:
- Inputs: surprise-blended frame tokens `u_tilde` (`[B, T, M, D]`), base
  VoE-weighted pooled descriptor `m_s_base` (`[B, M, D]`), and VoE temporal
  selection logits `voe_logits` (`[B, T, M]`).
- Outputs: refined tracklet slot tokens `[B, M, D]` in FP32.
- Zero-initializes `out_proj` so at initialization the refiner is a bit-exact
  residual identity over `m_s_base`, and bypasses `T <= 1` clips untouched.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class VoETemporalRefiner(nn.Module):
    """Per-slot temporal cross-attention with VoE logit bias and cross-slot mixing."""

    def __init__(
        self,
        embed_dim: int = 768,
        num_slots: int = 5,
        hidden_dim: int = 256,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        if hidden_dim <= 0 or num_heads <= 0 or hidden_dim % num_heads != 0:
            raise ValueError(
                f"hidden_dim ({hidden_dim}) must be positive and divisible by num_heads ({num_heads})."
            )
        if embed_dim <= 0 or num_slots <= 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) and num_slots ({num_slots}) must be positive."
            )
        self.embed_dim = int(embed_dim)
        self.num_slots = int(num_slots)
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.hidden_dim // self.num_heads

        self.norm_in = nn.LayerNorm(self.embed_dim)
        self.q_track = nn.Parameter(torch.zeros(1, self.num_slots, self.hidden_dim))
        nn.init.trunc_normal_(self.q_track, std=0.02)
        self.k_proj = nn.Linear(self.embed_dim, self.hidden_dim, bias=False)
        self.v_proj = nn.Linear(self.embed_dim, self.hidden_dim, bias=False)

        self.slot_norm = nn.LayerNorm(self.hidden_dim)
        self.slot_qkv = nn.Linear(self.hidden_dim, self.hidden_dim * 3, bias=True)
        self.slot_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=True)
        self.out_proj = nn.Linear(self.hidden_dim, self.embed_dim, bias=True)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, u_tilde: Tensor, m_s_base: Tensor, voe_logits: Tensor) -> Tensor:
        """Refine base VoE pooled slots over `T >= 2` frames strictly in FP32."""
        if u_tilde.shape[1] <= 1:
            return m_s_base

        bsz, seq_len, num_slots, _ = u_tilde.shape
        if num_slots != self.num_slots:
            raise ValueError(f"Expected {self.num_slots} slots, got {num_slots}.")

        with torch.amp.autocast(device_type=u_tilde.device.type, enabled=False):
            h = F.layer_norm(
                u_tilde.float(),
                (self.embed_dim,),
                self.norm_in.weight.float(),
                self.norm_in.bias.float(),
                self.norm_in.eps,
            )
            k = (
                F.linear(h, self.k_proj.weight.float())
                .view(bsz, seq_len, num_slots, self.num_heads, self.head_dim)
                .permute(0, 2, 3, 1, 4)
            )
            v = (
                F.linear(h, self.v_proj.weight.float())
                .view(bsz, seq_len, num_slots, self.num_heads, self.head_dim)
                .permute(0, 2, 3, 1, 4)
            )
            q = (
                self.q_track.float()
                .expand(bsz, -1, -1)
                .reshape(bsz, num_slots, self.num_heads, 1, self.head_dim)
            )

            bias = voe_logits.float().transpose(1, 2).unsqueeze(2).unsqueeze(3)
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim) + bias
            attn = F.softmax(scores, dim=-1)
            pooled = torch.matmul(attn, v).squeeze(3).reshape(bsz, num_slots, self.hidden_dim)

            sn = F.layer_norm(
                pooled,
                (self.hidden_dim,),
                self.slot_norm.weight.float(),
                self.slot_norm.bias.float(),
                self.slot_norm.eps,
            )
            qkv = (
                F.linear(sn, self.slot_qkv.weight.float(), self.slot_qkv.bias.float())
                .view(bsz, num_slots, 3, self.num_heads, self.head_dim)
                .permute(2, 0, 3, 1, 4)
            )
            slot_attn = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])
            slot_attn = slot_attn.transpose(1, 2).reshape(bsz, num_slots, self.hidden_dim)
            slot_out = F.linear(
                slot_attn, self.slot_proj.weight.float(), self.slot_proj.bias.float()
            )
            pooled = pooled + slot_out

            delta = F.linear(
                pooled, self.out_proj.weight.float(), self.out_proj.bias.float()
            )
            return m_s_base.float() + delta
