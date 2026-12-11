"""Self-supervised world-model, dense anchor, and composite losses for ELP-WM.

Pipeline role:
    Implements the training objectives and warmup schedules:
      - WorldModelTransitionLoss: parameter-free LN_nf + SmoothL1 over m_valid
      - DenseAnchorLoss: masked cosine alignment to frozen blocks.8 anchor E_f0
      - get_lambda_wm / is_voe_gamma_active: epoch-1-indexed warmup schedules
      - ELPWMCompositeLoss: combines L_ID, L_WM, and L_anchor into total loss
    All computations run in FP32 and preserve strict stop-gradient boundaries.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from src.losses.reid_losses import (
    BatchHardTripletLoss,
    CosineCircleLoss,
    LabelSmoothedCrossEntropy,
)


def get_lambda_wm(epoch: int, target_weight: float = 0.25, warmup_epochs: int = 5) -> float:
    """Compute linear warmup weight lambda_WM for 1-indexed epoch."""
    if warmup_epochs <= 1:
        return float(target_weight)
    if epoch <= 1:
        return 0.0
    if epoch >= warmup_epochs:
        return float(target_weight)
    return float(target_weight) * float(epoch - 1) / float(warmup_epochs - 1)


def is_voe_gamma_active(epoch: int, gamma_warmup_epochs: int = 5) -> bool:
    """Return whether VoE attention suppression gamma_+ is unlocked."""
    return bool(epoch > gamma_warmup_epochs)


class WorldModelTransitionLoss(nn.Module):
    """FP32 latent transition loss L_WM using parameter-free LayerNorm."""

    def __init__(self, embed_dim: int = 768, beta: float = 1.0) -> None:
        super().__init__()
        self.ln_nf = nn.LayerNorm(embed_dim, elementwise_affine=False)
        self.beta = float(beta)

    def forward(self, u_hat: Tensor, u: Tensor, m_valid: Tensor) -> Tensor:
        u_hat_f = u_hat.float()
        u_tgt_f = u.detach().float()
        mask = m_valid.bool()
        if not mask.any():
            return u_hat_f.sum() * 0.0

        pred_norm = self.ln_nf(u_hat_f)[mask]
        tgt_norm = self.ln_nf(u_tgt_f)[mask]
        return F.smooth_l1_loss(pred_norm, tgt_norm, reduction="mean", beta=self.beta)


class DenseAnchorLoss(nn.Module):
    """FP32 intermediate dense anchor loss L_anchor at blocks.8."""

    def __init__(self, eps: float = 1e-12) -> None:
        super().__init__()
        self.eps = float(eps)

    def forward(self, z8: Tensor, z8_anchor: Tensor, patch_valid: Tensor) -> Tensor:
        z8_f = z8.float()
        anc_f = z8_anchor.detach().float()
        mask = patch_valid.bool()
        if not mask.any():
            return z8_f.sum() * 0.0

        cos_sim = F.cosine_similarity(z8_f[mask], anc_f[mask], dim=-1, eps=self.eps)
        return (1.0 - cos_sim).mean()


class ELPWMCompositeLoss(nn.Module):
    """Composite training objective combining L_ID, L_WM, L_anchor, L_vis, and L_xview."""

    def __init__(
        self,
        embed_dim: int = 768,
        ce_epsilon: float = 0.1,
        triplet_margin: float = 0.3,
        wm_target_weight: float = 0.25,
        wm_warmup_epochs: int = 5,
        anchor_weight: float = 0.10,
        gamma_warmup_epochs: int = 5,
        soft_margin: bool = False,
        part_loss_weight: float = 1.0,
        metric_loss: str = "triplet",
        circle_margin: float = 0.25,
        circle_gamma: float = 32.0,
        visibility_gated_part_loss: bool = False,
        lambda_vis: float = 0.0,
        lambda_xview: float = 0.0,
    ) -> None:
        super().__init__()
        if metric_loss not in ("triplet", "cosine_triplet", "circle"):
            raise ValueError(f"metric_loss must be 'triplet', 'cosine_triplet', or 'circle', got {metric_loss!r}")
        self.embed_dim = int(embed_dim)
        self.part_loss_weight = float(part_loss_weight)
        self.metric_loss = metric_loss
        self.visibility_gated_part_loss = bool(visibility_gated_part_loss)
        self.ce_loss = LabelSmoothedCrossEntropy(epsilon=ce_epsilon)
        if metric_loss == "circle":
            self.triplet_loss: nn.Module = CosineCircleLoss(margin=circle_margin, gamma=circle_gamma)
        else:
            metric = "cosine" if metric_loss == "cosine_triplet" else "euclidean"
            self.triplet_loss = BatchHardTripletLoss(margin=triplet_margin, soft_margin=soft_margin, metric=metric)
        self.wm_loss = WorldModelTransitionLoss(embed_dim=embed_dim)
        self.anchor_loss = DenseAnchorLoss()
        self.wm_target_weight = float(wm_target_weight)
        self.wm_warmup_epochs = int(wm_warmup_epochs)
        self.anchor_weight = float(anchor_weight)
        self.gamma_warmup_epochs = int(gamma_warmup_epochs)
        self.lambda_vis = float(lambda_vis)
        self.lambda_xview = float(lambda_xview)

    def forward(
        self,
        model_out: dict[str, Any],
        pids: Tensor,
        m_valid: Tensor | None = None,
        patch_valid: Tensor | None = None,
        epoch: int = 1,
        use_wm_loss: bool = True,
        use_anchor_loss: bool = True,
        stripe_visible: Tensor | None = None,
    ) -> dict[str, Tensor]:
        part_logits = model_out.get("part_logits")
        part_f_id = model_out.get("part_f_id")
        if (
            part_logits is not None
            and part_f_id is not None
            and len(part_logits) > 0
            and len(part_f_id) > 0
        ):
            global_ce = self.ce_loss(model_out["logits"], pids)
            global_emb = model_out["f_id"][:, : self.embed_dim]
            global_triplet = self.triplet_loss(global_emb, pids)
            part_vis = (
                stripe_visible.float().mean(dim=1).clamp(min=0.1)
                if self.visibility_gated_part_loss and stripe_visible is not None
                else None
            )
            part_ce = torch.stack(
                [
                    self.ce_loss(
                        pl,
                        pids,
                        sample_weights=None if part_vis is None else part_vis[:, idx],
                    )
                    for idx, pl in enumerate(part_logits)
                ]
            ).mean()
            part_triplet = torch.stack(
                [self.triplet_loss(pf, pids) for pf in part_f_id]
            ).mean()
            ce = global_ce + self.part_loss_weight * part_ce
            triplet = global_triplet + self.part_loss_weight * part_triplet
        else:
            ce = self.ce_loss(model_out["logits"], pids)
            triplet = self.triplet_loss(model_out["f_id"], pids)
        id_loss = ce + triplet

        zero = id_loss.new_zeros(())
        lambda_wm_val = (
            get_lambda_wm(epoch, self.wm_target_weight, self.wm_warmup_epochs)
            if use_wm_loss
            else 0.0
        )

        u_hat_wm = model_out.get("u_hat_wm")
        u_tok = model_out.get("u")
        if use_wm_loss and u_hat_wm is not None and u_tok is not None and m_valid is not None:
            wm = self.wm_loss(u_hat_wm, u_tok, m_valid)
        else:
            wm = zero

        z8 = model_out.get("z8")
        z8_anc = model_out.get("z8_anchor")
        if use_anchor_loss and z8 is not None and z8_anc is not None:
            if patch_valid is None:
                patch_valid = torch.ones(z8.shape[:-1], dtype=torch.bool, device=z8.device)
            anchor = self.anchor_loss(z8, z8_anc, patch_valid)
            anc_term = self.anchor_weight * anchor
        else:
            anchor = zero
            anc_term = zero

        total = id_loss + lambda_wm_val * wm + anc_term

        vis_logits = model_out.get("vis_logits")
        if self.lambda_vis > 0.0 and vis_logits is not None and stripe_visible is not None:
            vis = F.binary_cross_entropy_with_logits(
                vis_logits.float(), stripe_visible.float().to(vis_logits.device)
            )
        else:
            vis = zero

        m_hat_xview = model_out.get("m_hat_xview")
        m_s = model_out.get("m_s")
        xview_w = get_lambda_wm(epoch, self.lambda_xview, self.wm_warmup_epochs) if use_wm_loss else 0.0
        if use_wm_loss and self.lambda_xview > 0.0 and m_hat_xview is not None and m_s is not None:
            bsz = pids.shape[0]
            pos_mask = (pids[:, None] == pids[None, :]) & (~torch.eye(bsz, dtype=torch.bool, device=pids.device))
            valid = pos_mask.any(dim=1)
            if valid.any():
                pos_w = pos_mask[valid].float()
                pos_w = pos_w / pos_w.sum(dim=1, keepdim=True)
                m_s_tgt = m_s.detach().float()
                m_pos_tgt = torch.einsum("vb,bmd->vmd", pos_w.to(m_s_tgt.device), m_s_tgt)
                xview = F.smooth_l1_loss(
                    self.wm_loss.ln_nf(m_hat_xview[valid].float()),
                    self.wm_loss.ln_nf(m_pos_tgt),
                    reduction="mean",
                    beta=self.wm_loss.beta,
                )
            else:
                xview = zero
        else:
            xview = zero

        total = total + self.lambda_vis * vis + xview_w * xview
        lambda_wm_tensor = id_loss.new_tensor(lambda_wm_val, dtype=torch.float32)

        out: dict[str, Tensor] = {
            "total": total,
            "ce": ce,
            "triplet": triplet,
            "id": id_loss,
            "wm": wm,
            "anchor": anchor,
            "lambda_wm": lambda_wm_tensor,
        }
        if self.lambda_vis > 0.0:
            out["vis"] = vis
        if self.lambda_xview > 0.0:
            out["xview"] = xview
        return out
