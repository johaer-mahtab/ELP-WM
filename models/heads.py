"""Spatially separated BNNeck and Re-ID classification head.

Pipeline role:
- Projects aggregated entity-slot states `M_S` (`[B, 5, D]`) into a
  spatially separated `1792`-d identity descriptor `[M_S0; p1; p2; p3; p4]`
  via 4 independent body-zone linear maps (`768 -> 256`, `mode="part"`),
  or consumes a `768`-d global feature (`mode="global"` for `B0`), followed
  by `BNNeck` (zero-bias frozen BatchNorm1d) and bias-free linear classifier.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def _make_bnneck(dim: int) -> nn.BatchNorm1d:
    """Create a zero-bias frozen BatchNorm1d neck for Re-ID features."""
    bn = nn.BatchNorm1d(dim)
    nn.init.constant_(bn.weight, 1.0)
    nn.init.constant_(bn.bias, 0.0)
    bn.bias.requires_grad_(False)
    return bn


class SeparatedBNNeckHead(nn.Module):
    """Spatially separated part projections + BNNeck + cosine-ready classifier.

    Inputs:
    - m_s: `[B, 1 + num_parts, embed_dim]` for `mode="part"`, or
      `[B, embed_dim]` / `[B, 1 + num_parts, embed_dim]` for `mode="global"`.

    Outputs:
    - dict with `"f_id"` (pre-BNNeck for Triplet), `"f_hat_id"` (post-BNNeck
      for matching), `"logits"` (`[B, num_classes]` for LS-CE), and optional
      `"part_f_id"` / `"part_logits"` when `per_part_heads=True`.
    """

    def __init__(
        self,
        embed_dim: int = 768,
        part_dim: int = 256,
        num_parts: int = 4,
        num_classes: int = 625,
        mode: str = "part",
        per_part_heads: bool = False,
    ) -> None:
        super().__init__()
        if mode not in ("part", "global"):
            raise ValueError(f"Unsupported head mode: {mode!r}")
        self.mode = mode
        self.per_part_heads = bool(per_part_heads)
        self.embed_dim = embed_dim
        self.part_dim = part_dim
        self.num_parts = num_parts
        self.num_classes = num_classes

        if mode == "part":
            self.part_projs: nn.ModuleList | None = nn.ModuleList(
                [nn.Linear(embed_dim, part_dim) for _ in range(num_parts)]
            )
            self.feat_dim = embed_dim + num_parts * part_dim
        else:
            self.part_projs = None
            self.feat_dim = embed_dim

        if mode == "part" and self.per_part_heads:
            self.bnneck: nn.BatchNorm1d | None = None
            self.classifier: nn.Linear | None = None
            self.global_bnneck: nn.BatchNorm1d | None = _make_bnneck(embed_dim)
            self.global_classifier: nn.Linear | None = nn.Linear(embed_dim, num_classes, bias=False)
            self.part_bnnecks: nn.ModuleList | None = nn.ModuleList(
                [_make_bnneck(part_dim) for _ in range(num_parts)]
            )
            self.part_classifiers: nn.ModuleList | None = nn.ModuleList(
                [nn.Linear(part_dim, num_classes, bias=False) for _ in range(num_parts)]
            )
        else:
            self.bnneck = _make_bnneck(self.feat_dim)
            self.classifier = nn.Linear(self.feat_dim, num_classes, bias=False)
            self.global_bnneck = None
            self.global_classifier = None
            self.part_bnnecks = None
            self.part_classifiers = None

    def forward(self, m_s: Tensor) -> dict[str, Any]:
        if self.mode == "part" and self.per_part_heads:
            assert (
                self.part_projs is not None
                and self.global_bnneck is not None
                and self.global_classifier is not None
                and self.part_bnnecks is not None
                and self.part_classifiers is not None
            )
            f_global = m_s[:, 0].float()
            f_parts = [proj(m_s[:, idx + 1]).float() for idx, proj in enumerate(self.part_projs)]
            f_hat_global = self.global_bnneck(f_global)
            f_hat_parts = [bn(fp) for bn, fp in zip(self.part_bnnecks, f_parts)]
            f_id = torch.cat([f_global, *f_parts], dim=-1)
            f_hat_id = torch.cat([f_hat_global, *f_hat_parts], dim=-1)
            logits = F.linear(f_hat_global, self.global_classifier.weight.float())
            part_logits = [
                F.linear(fhp, cls.weight.float())
                for fhp, cls in zip(f_hat_parts, self.part_classifiers)
            ]
            return {
                "f_id": f_id,
                "f_hat_id": f_hat_id,
                "logits": logits,
                "part_f_id": f_parts,
                "part_logits": part_logits,
            }

        if self.mode == "part":
            assert self.part_projs is not None
            parts = [proj(m_s[:, idx + 1]) for idx, proj in enumerate(self.part_projs)]
            f_id = torch.cat([m_s[:, 0], *parts], dim=-1)
        else:
            f_id = m_s[:, 0] if m_s.ndim == 3 else m_s

        assert self.bnneck is not None and self.classifier is not None
        f_id = f_id.float()
        f_hat_id = self.bnneck(f_id)
        logits = F.linear(f_hat_id, self.classifier.weight.float())
        return {
            "f_id": f_id,
            "f_hat_id": f_hat_id,
            "logits": logits,
            "part_f_id": None,
            "part_logits": None,
        }
