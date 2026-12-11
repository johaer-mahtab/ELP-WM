"""Stripe-isolated local part Transformer branch for ELP-WM.

Pipeline role:
- `LocalPartBranch` mirrors the last ViT block (`blocks[-1]`) and final LayerNorm
  (`norm`) independently on each horizontal body-part stripe of `pre_last`
  (`cls_tok` + stripe patches), preventing cross-stripe attention leakage and
  producing per-stripe `local_patch_grid` and `local_part_cls` representations.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from src.models.tokenizer import get_part_row_slices
from src.models.vit_backbone import ViTBackbone, ViTBlock


class LocalPartBranch(nn.Module):
    """Last-layer ViT block + LayerNorm applied per horizontal body-part stripe.

    Inputs:
    - pre_last: `[B, T, 1 + H_p * W_p, D]` tokens right before `backbone.blocks[-1]`.
    - grid_size: `(H_p, W_p)` spatial patch grid dimensions.

    Outputs:
    - dict with `"local_patch_grid"` (`[B, T, H_p, W_p, D]`) and
      `"local_part_cls"` (`[B, T, num_parts, D]`).
    """

    def __init__(
        self,
        embed_dim: int = 768,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        stride: int = 12,
        num_parts: int = 4,
        drop_path: float = 0.0,
        patch_shift: bool = False,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.stride = stride
        self.num_parts = num_parts
        self.patch_shift = patch_shift
        self.block = ViTBlock(embed_dim, num_heads, mlp_ratio, drop_path)
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)

    def init_from_backbone(self, backbone: ViTBackbone) -> None:
        """Copy `backbone.blocks[-1]` and `backbone.norm` weights into this branch."""
        self.block.load_state_dict(backbone.blocks[-1].state_dict())
        self.norm.load_state_dict(backbone.norm.state_dict())

    def forward(self, pre_last: Tensor, grid_size: tuple[int, int]) -> dict[str, Tensor]:
        bsz, seq_len, num_tokens, dim = pre_last.shape
        h_p, w_p = grid_size
        if num_tokens != 1 + h_p * w_p:
            raise ValueError(
                f"Expected 1 + {h_p}*{w_p} tokens in pre_last, got {num_tokens}."
            )
        flat = pre_last.reshape(bsz * seq_len, num_tokens, dim)
        cls_tok = flat[:, :1, :]
        patch_grid = flat[:, 1:, :].reshape(bsz * seq_len, h_p, w_p, dim)
        slices = get_part_row_slices(self.stride, h_p=h_p, num_parts=self.num_parts)

        stripe_grids: list[Tensor] = []
        stripe_cls: list[Tensor] = []
        for r0, r1 in slices:
            p = patch_grid[:, r0:r1, :, :]
            if self.training and self.patch_shift and w_p > 1:
                shift = int(torch.randint(0, w_p, ()).item())
                p = torch.roll(p, shifts=shift, dims=2)
            stripe_h = r1 - r0
            seq = torch.cat([cls_tok, p.reshape(bsz * seq_len, stripe_h * w_p, dim)], dim=1)
            out_s = self.norm(self.block(seq))
            stripe_cls.append(out_s[:, 0].reshape(bsz, seq_len, dim))
            stripe_grids.append(out_s[:, 1:].reshape(bsz, seq_len, stripe_h, w_p, dim))

        return {
            "local_patch_grid": torch.cat(stripe_grids, dim=2),
            "local_part_cls": torch.stack(stripe_cls, dim=2),
        }
