"""Supervised Video Re-ID loss functions for ELP-WM.

Pipeline role:
    Computes the supervised identity objective L_ID over the aggregated entity
    representation produced by ELP-WM's VoE aggregator and separated BNNeck head:
      - LabelSmoothedCrossEntropy on post-BNNeck classification logits [B, C]
      - BatchHardTripletLoss (euclidean or cosine) on pre-BNNeck descriptors [B, D]
      - CosineCircleLoss on pre-BNNeck descriptors [B, D]
    All computations run strictly in FP32 to avoid AMP underflow/overflow.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class LabelSmoothedCrossEntropy(nn.Module):
    """FP32 label-smoothed cross-entropy loss for identity classification.

    Inputs:
        logits: Tensor of shape [B, C] containing unnormalized class scores.
        targets: Integer Tensor of shape [B] with class indices in [0, C - 1].

    Outputs:
        Scalar FP32 Tensor representing mean label-smoothed cross-entropy.

    Pipeline role:
        Supervises post-BNNeck classifier logits (e.g., 1792 -> 625 on MARS)
        with uniform label smoothing epsilon=0.1.
    """

    def __init__(self, epsilon: float = 0.1) -> None:
        super().__init__()
        if not 0.0 <= epsilon < 1.0:
            raise ValueError(f"epsilon must be in [0, 1), got {epsilon}")
        self.epsilon = float(epsilon)

    def forward(
        self,
        logits: Tensor,
        targets: Tensor,
        sample_weights: Tensor | None = None,
    ) -> Tensor:
        logits_f = logits.float()
        if logits_f.numel() == 0 or logits_f.shape[0] == 0:
            return logits_f.sum() * 0.0

        log_probs = F.log_softmax(logits_f, dim=-1)
        nll = -log_probs.gather(dim=-1, index=targets.long().unsqueeze(1)).squeeze(1)
        smooth_loss = -log_probs.mean(dim=-1)
        loss = (1.0 - self.epsilon) * nll + self.epsilon * smooth_loss
        if sample_weights is None:
            return loss.mean()
        w = sample_weights.float().to(loss.device).reshape(loss.shape).clamp(min=0.0)
        w_sum = w.sum()
        if w_sum > 0:
            return (loss * w).sum() / w_sum.clamp(min=1e-6)
        return loss.sum() * 0.0


class BatchHardTripletLoss(nn.Module):
    """FP32 batch-hard triplet loss over pre-BNNeck Re-ID embeddings.

    Inputs:
        embeddings: Tensor of shape [B, D] (pre-BNNeck descriptor f_id).
        pids: Integer Tensor of shape [B] containing person identity labels.

    Outputs:
        Scalar FP32 Tensor with hinge-margin batch-hard triplet loss.

    Pipeline role:
        Enforces metric separation on pre-BNNeck f_id during PK-T training.
        Uses safe sqrt(clamp(dist_sq, min=1e-12)) so gradients remain finite
        even when embeddings coincide, and returns 0.0 cleanly when a batch
        contains no anchors with both a valid positive and a valid negative.
    """

    def __init__(
        self,
        margin: float = 0.3,
        soft_margin: bool = False,
        metric: str = "euclidean",
    ) -> None:
        super().__init__()
        if margin < 0.0:
            raise ValueError(f"margin must be non-negative, got {margin}")
        if metric not in ("euclidean", "cosine"):
            raise ValueError(f"metric must be 'euclidean' or 'cosine', got {metric!r}")
        self.margin = float(margin)
        self.soft_margin = bool(soft_margin)
        self.metric = metric

    def forward(self, embeddings: Tensor, pids: Tensor) -> Tensor:
        emb = embeddings.float()
        batch_size = emb.shape[0]
        if batch_size < 2:
            return emb.sum() * 0.0

        if self.metric == "cosine":
            emb_n = F.normalize(emb, p=2, dim=-1, eps=1e-12)
            dist_mat = (1.0 - emb_n @ emb_n.t()).clamp(min=0.0)
        else:
            sq_norms = emb.pow(2).sum(dim=1, keepdim=True)
            dist_sq = sq_norms + sq_norms.t() - 2.0 * (emb @ emb.t())
            dist_mat = torch.sqrt(torch.clamp(dist_sq, min=1e-12))

        pids_col = pids.view(-1, 1)
        same_pid = pids_col == pids_col.t()
        eye = torch.eye(batch_size, dtype=torch.bool, device=emb.device)
        pos_mask = same_pid & (~eye)
        neg_mask = ~same_pid

        valid_anchor = pos_mask.any(dim=1) & neg_mask.any(dim=1)
        if not valid_anchor.any():
            return emb.sum() * 0.0

        dist_pos = dist_mat.masked_fill(~pos_mask, -1.0)
        dist_neg = dist_mat.masked_fill(~neg_mask, float("inf"))

        hardest_pos = dist_pos[valid_anchor].max(dim=1).values
        hardest_neg = dist_neg[valid_anchor].min(dim=1).values
        if self.soft_margin:
            return F.softplus(hardest_pos - hardest_neg).mean()
        return F.relu(hardest_pos - hardest_neg + self.margin).mean()


class CosineCircleLoss(nn.Module):
    """FP32 pairwise Circle Loss over L2-normalized Re-ID embeddings.

    Inputs:
        embeddings: Tensor of shape [B, D].
        pids: Integer Tensor of shape [B] containing person identity labels.

    Outputs:
        Scalar FP32 Circle Loss averaged over anchors with valid positive and
        negative pairs (0.0 when no valid anchor exists).

    Pipeline role:
        Provides adaptive gradient weighting across cosine similarity pairs
        with self-paced margins around (1 - margin) and margin.
    """

    def __init__(self, margin: float = 0.25, gamma: float = 32.0) -> None:
        super().__init__()
        if not 0.0 <= margin < 1.0:
            raise ValueError(f"margin must be in [0, 1), got {margin}")
        if gamma <= 0.0:
            raise ValueError(f"gamma must be positive, got {gamma}")
        self.margin = float(margin)
        self.gamma = float(gamma)

    def forward(self, embeddings: Tensor, pids: Tensor) -> Tensor:
        emb_n = F.normalize(embeddings.float(), p=2, dim=-1, eps=1e-12)
        batch_size = emb_n.shape[0]
        if batch_size < 2:
            return emb_n.sum() * 0.0

        sim_mat = emb_n @ emb_n.t()
        pids_col = pids.view(-1, 1)
        same_pid = pids_col == pids_col.t()
        eye = torch.eye(batch_size, dtype=torch.bool, device=emb_n.device)
        pos_mask = same_pid & (~eye)
        neg_mask = ~same_pid
        if not pos_mask.any() or not neg_mask.any():
            return emb_n.sum() * 0.0

        valid_anchor = pos_mask.any(dim=1) & neg_mask.any(dim=1)
        if not valid_anchor.any():
            return emb_n.sum() * 0.0

        m = self.margin
        o_p, o_n = 1.0 + m, -m
        delta_p, delta_n = 1.0 - m, m
        alpha_p = F.relu(o_p - sim_mat).detach()
        alpha_n = F.relu(sim_mat - o_n).detach()

        logit_p = (-self.gamma * alpha_p * (sim_mat - delta_p)).masked_fill(~pos_mask, float("-inf"))
        logit_n = (self.gamma * alpha_n * (sim_mat - delta_n)).masked_fill(~neg_mask, float("-inf"))
        return F.softplus(
            torch.logsumexp(logit_n[valid_anchor], dim=1)
            + torch.logsumexp(logit_p[valid_anchor], dim=1)
        ).mean()
