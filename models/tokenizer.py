"""Entity-local horizontal body-part tokenizer for ELP-WM.

Pipeline role:
- Converts post-norm ViT outputs (`cls` `[B, T, D]` and `patch_grid`
  `[B, T, H_p, W_p, D]`, optionally blended with `local_part_cls`
  `[B, T, num_parts, D]`) into `M = 1 + num_parts` (`5`) entity-local tokens
  per frame `U` (`[B, T, 5, D]`) via horizontal row pooling (`mean`,
  zero-initialized spatial attention `attn`, or Gaussian-prior query
  attention `soft_prior`), LayerNorm (`ln_part`), and part embeddings (`e_part`).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

_STRIDE_12_SLICES: tuple[tuple[int, int], ...] = ((0, 5), (5, 10), (10, 16), (16, 21))
_STRIDE_16_SLICES: tuple[tuple[int, int], ...] = ((0, 4), (4, 8), (8, 12), (12, 16))


def get_part_row_slices(
    stride: int, h_p: int | None = None, num_parts: int = 4
) -> tuple[tuple[int, int], ...]:
    """Return contiguous horizontal row slices `(start, end)` for body zones.

    Inputs:
    - stride: ViT patch stride (`12` or `16` in standard runs).
    - h_p: Optional spatial patch grid height (used for synthetic test grids).
    - num_parts: Number of horizontal body zones (default `4`).

    Outputs:
    - Tuple of `(row_start, row_end)` half-open intervals covering `0..H_p`.
    """
    if num_parts == 4:
        if stride == 12 and (h_p is None or h_p == 21):
            return _STRIDE_12_SLICES
        if stride == 16 and (h_p is None or h_p == 16):
            return _STRIDE_16_SLICES
    if h_p is None:
        raise ValueError(f"h_p must be provided for non-standard stride={stride}, num_parts={num_parts}.")
    if h_p <= 0:
        raise ValueError(f"Patch grid height h_p={h_p} must be positive.")
    if h_p < num_parts:
        return tuple(((i * h_p) // num_parts, (i * h_p) // num_parts + 1) for i in range(num_parts))
    edges = [round(i * h_p / num_parts) for i in range(num_parts + 1)]
    return tuple((edges[i], edges[i + 1]) for i in range(num_parts))


class EntityPartTokenizer(nn.Module):
    """Pool spatial ViT patches into entity-local body-part tokens `U`.

    Inputs:
    - cls_tok: `[B, T, D]` global frame CLS token.
    - patch_grid: `[B, T, H_p, W_p, D]` normalized spatial patch tokens.
    - local_part_cls: Optional `[B, T, num_parts, D]` stripe CLS tokens.

    Outputs:
    - U: `[B, T, 1 + num_parts, D]` entity-slot sequence (`m=0` is CLS,
      `m=1..num_parts` are head/shoulders, upper torso, lower torso, legs).
    """

    def __init__(
        self,
        embed_dim: int = 768,
        stride: int = 12,
        num_parts: int = 4,
        pool_mode: str = "mean",
    ) -> None:
        super().__init__()
        if pool_mode not in ("mean", "attn", "soft_prior"):
            raise ValueError(
                f"Unsupported pool_mode {pool_mode!r}; expected 'mean', 'attn', or 'soft_prior'."
            )
        self.embed_dim = embed_dim
        self.stride = stride
        self.num_parts = num_parts
        self.pool_mode = pool_mode
        self.spatial_attn: nn.ModuleList | None = None
        self.part_queries: nn.Parameter | None = None
        self.q_proj: nn.Linear | None = None
        self.k_proj: nn.Linear | None = None
        self.prior_scale: nn.Parameter | None = None
        self._d_attn = min(128, embed_dim)
        if pool_mode == "attn":
            self.spatial_attn = nn.ModuleList(
                [
                    nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, 1, bias=False))
                    for _ in range(num_parts)
                ]
            )
            for mod in self.spatial_attn:
                nn.init.zeros_(mod[1].weight)
        elif pool_mode == "soft_prior":
            self.part_queries = nn.Parameter(torch.zeros(num_parts, embed_dim))
            nn.init.trunc_normal_(self.part_queries, std=0.02)
            self.q_proj = nn.Linear(embed_dim, self._d_attn, bias=False)
            self.k_proj = nn.Linear(embed_dim, self._d_attn, bias=False)
            nn.init.zeros_(self.k_proj.weight)
            self.prior_scale = nn.Parameter(
                torch.tensor(math.log(math.expm1(2.0)), dtype=torch.float32)
            )
        self.ln_part = nn.LayerNorm(embed_dim)
        self.e_part = nn.Parameter(torch.zeros(1, 1, 1 + num_parts, embed_dim))
        nn.init.trunc_normal_(self.e_part, std=0.02)

    def _pool_soft_prior(self, patch_grid: Tensor) -> Tensor:
        assert self.part_queries is not None and self.q_proj is not None
        assert self.k_proj is not None and self.prior_scale is not None
        b, t, h_p, w_p, d = patch_grid.shape
        flat = patch_grid.reshape(b, t, h_p * w_p, d)
        q = self.q_proj(self.part_queries.to(self.q_proj.weight.dtype)).float()
        k = self.k_proj(flat.to(self.k_proj.weight.dtype)).float()
        logits = torch.einsum("sd,btnd->btsn", q, k) / math.sqrt(self._d_attn)
        y = (torch.arange(h_p, device=patch_grid.device, dtype=torch.float32) + 0.5) / h_p
        centers = (
            torch.arange(self.num_parts, device=patch_grid.device, dtype=torch.float32) + 0.5
        ) / self.num_parts
        sigma = 1.0 / self.num_parts
        prior_y = -0.5 * ((y.unsqueeze(0) - centers.unsqueeze(1)) / sigma) ** 2
        prior = prior_y.unsqueeze(-1).expand(self.num_parts, h_p, w_p).reshape(
            1, 1, self.num_parts, h_p * w_p
        )
        logits = logits + F.softplus(self.prior_scale.float()) * prior
        attn = F.softmax(logits, dim=-1)
        return torch.einsum("btsn,btnd->btsd", attn, flat.float()).to(patch_grid.dtype)

    def forward(
        self, cls_tok: Tensor, patch_grid: Tensor, local_part_cls: Tensor | None = None
    ) -> Tensor:
        b, t, h_p, _, d = patch_grid.shape
        if self.pool_mode == "soft_prior":
            parts_tensor = self._pool_soft_prior(patch_grid)
        else:
            slices = get_part_row_slices(self.stride, h_p=h_p, num_parts=self.num_parts)
            if self.pool_mode == "mean":
                parts = [patch_grid[:, :, r0:r1, :, :].mean(dim=(2, 3)) for r0, r1 in slices]
            else:
                assert self.spatial_attn is not None
                parts = []
                for s, (r0, r1) in enumerate(slices):
                    flat = patch_grid[:, :, r0:r1, :, :].reshape(b, t, -1, d)
                    w = F.softmax(self.spatial_attn[s](flat).float().squeeze(-1), dim=-1)
                    pooled = (w.unsqueeze(-1) * flat.float()).sum(dim=2).to(patch_grid.dtype)
                    parts.append(pooled)
            parts_tensor = torch.stack(parts, dim=2)
        if local_part_cls is not None:
            parts_tensor = 0.5 * (parts_tensor + local_part_cls)
        tokens = torch.cat([cls_tok.unsqueeze(2), parts_tensor], dim=2)
        return self.ln_part(tokens) + self.e_part
