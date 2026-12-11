"""Salience-guarded Violation-of-Expectation (VoE) temporal aggregator.

Pipeline role:
- Aggregates frame-level entity tokens `U` (`[B, T, 5, D]`) and stop-grad
  LOFO predictions `U_hat_lofo` (`[B, T, 5, D]`) into a static tracklet
  representation `m_s` (`[B, 5, D]`) and per-part reliability scores `r_s`
  (`[B, 4]` in `[r_min, 1.0]`) for pairwise reliability-weighted matching.
- Uses parameter-free `LN_nf` (`elementwise_affine=False`), salience guard
  `sigmoid(s_bar - s)` (`linear` or `per_slot_mlp`), and bounded
  observation/reliability gating (`g_min`, `r_min`). All internal math runs in FP32.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from src.models.temporal_refiner import VoETemporalRefiner


_DEFAULT_SURPRISE_BETAS: dict[str, tuple[float, float]] = {
    "cosine": (2.5, 3.5),
    "rms": (2.0, 2.0),
    "l2": (2.0, 0.1),
}


def _inv_softplus(value: float) -> float:
    if value <= 0.0:
        raise ValueError(f"Expected positive softplus target, got {value}.")
    if value > 20.0:
        return value
    return math.log(math.expm1(value))


class VoESurpriseAggregator(nn.Module):
    """Salience-guarded VoE surprise gating and temporal aggregation.

    Inputs:
    - u: `[B, T, 5, D]` entity-local tokens from `EntityPartTokenizer`.
    - u_hat_lofo: Optional `[B, T, 5, D]` LOFO predictions (`None` when `T=1` or
      VoE disabled). Detached internally via `.detach()`.
    - voe_gamma_enabled: If False (e.g. warmup epochs 1..5), clamps `gamma_+=0`.

    Outputs:
    - dict with `"m_s"` `[B, 5, D]`, `"r_s"` `[B, 4]`, `"e_tm"` `[B, T, 5]`,
      `"alpha_tm"` `[B, T, 5]`, `"g_tm"` `[B, T, 5]`, `"s_tm"` `[B, T, 5]`,
      and `"vis_logits"` (`[B, T, 4]` or `None`).
    """

    def __init__(
        self,
        embed_dim: int = 768,
        num_parts: int = 4,
        use_voe_attn: bool = True,
        use_latent_completion: bool = True,
        g_min: float = 0.5,
        r_min: float = 0.5,
        salience_mode: str = "linear",
        surprise_mode: str = "cosine",
        beta_0_init: float | None = None,
        beta_1_init: float | None = None,
        gamma_init: float = 0.5,
        use_visibility_head: bool = False,
        temporal_refiner: bool = False,
        temporal_dim: int = 256,
        temporal_heads: int = 4,
    ) -> None:
        super().__init__()
        if not 0.0 <= float(r_min) <= 1.0:
            raise ValueError(f"Expected 0.0 <= r_min <= 1.0, got {r_min}.")
        if salience_mode not in ("linear", "per_slot_mlp"):
            raise ValueError(
                f"Unsupported salience_mode {salience_mode!r}; expected 'linear' or 'per_slot_mlp'."
            )
        if surprise_mode not in _DEFAULT_SURPRISE_BETAS:
            raise ValueError(
                f"Unsupported surprise_mode {surprise_mode!r}; expected 'cosine', 'rms', or 'l2'."
            )
        default_b0, default_b1 = _DEFAULT_SURPRISE_BETAS[surprise_mode]
        b0_init = default_b0 if beta_0_init is None else float(beta_0_init)
        b1_init = default_b1 if beta_1_init is None else float(beta_1_init)
        self.embed_dim = embed_dim
        self.num_parts = num_parts
        self.use_voe_attn = use_voe_attn
        self.use_latent_completion = use_latent_completion
        self.g_min = float(g_min)
        self.r_min = float(r_min)
        self.salience_mode = salience_mode
        self.surprise_mode = surprise_mode
        self.use_visibility_head = bool(use_visibility_head)

        if salience_mode == "linear":
            self.w_q: nn.Linear | None = nn.Linear(embed_dim, 1, bias=False)
            self.slot_salience: nn.ModuleList | None = None
        else:
            hidden = min(128, embed_dim)
            self.w_q = None
            self.slot_salience = nn.ModuleList([
                nn.Sequential(nn.Linear(embed_dim, hidden), nn.GELU(), nn.Linear(hidden, 1, bias=False))
                for _ in range(1 + num_parts)
            ])
        self.gamma_raw = nn.Parameter(torch.tensor(_inv_softplus(gamma_init), dtype=torch.float32))
        self.beta_0 = nn.Parameter(torch.tensor(b0_init, dtype=torch.float32))
        self.beta_1_raw = nn.Parameter(torch.tensor(_inv_softplus(b1_init), dtype=torch.float32))
        self.ln_nf = nn.LayerNorm(embed_dim, elementwise_affine=False)

        if self.use_visibility_head:
            vis_hidden = min(64, embed_dim)
            self.vis_head: nn.ModuleList | None = nn.ModuleList([
                nn.Sequential(nn.Linear(embed_dim, vis_hidden), nn.GELU(), nn.Linear(vis_hidden, 1))
                for _ in range(num_parts)
            ])
            for mod in self.vis_head:
                nn.init.constant_(mod[2].bias, 2.0)
            self.vis_attn_raw: nn.Parameter | None = nn.Parameter(
                torch.tensor(_inv_softplus(0.25), dtype=torch.float32)
            )
        else:
            self.vis_head = None
            self.vis_attn_raw = None

        self.temporal_refiner: VoETemporalRefiner | None = (
            VoETemporalRefiner(embed_dim, 1 + num_parts, temporal_dim, temporal_heads)
            if temporal_refiner else None
        )

    def _run_slot_mlps(self, mlps: nn.ModuleList, x: Tensor) -> Tensor:
        scores = []
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x_f = x.float()
            for idx, mlp in enumerate(mlps):
                fc1, fc2 = mlp[0], mlp[2]
                b1 = None if fc1.bias is None else fc1.bias.float()
                b2 = None if fc2.bias is None else fc2.bias.float()
                h = F.gelu(F.linear(x_f[:, :, idx, :], fc1.weight.float(), b1))
                scores.append(F.linear(h, fc2.weight.float(), b2).squeeze(-1))
        return torch.stack(scores, dim=-1)

    def _compute_salience(self, u_norm: Tensor) -> Tensor:
        if self.salience_mode == "linear":
            assert self.w_q is not None
            return F.linear(u_norm, self.w_q.weight.float()).squeeze(-1).float()
        assert self.slot_salience is not None
        return self._run_slot_mlps(self.slot_salience, u_norm)

    def forward(
        self,
        u: Tensor,
        u_hat_lofo: Tensor | None = None,
        voe_gamma_enabled: bool = True,
    ) -> dict[str, Any]:
        u_fp32 = u.float()
        bsz, seq_len, n_tok, _ = u_fp32.shape
        u_norm = self.ln_nf(u_fp32).float()
        s = self._compute_salience(u_norm)
        vis_logits = self._run_slot_mlps(self.vis_head, u_norm[:, :, 1:, :]) if self.vis_head is not None else None
        vis_prob = torch.sigmoid(vis_logits) if vis_logits is not None else None

        if seq_len == 1:
            r_s_t1 = (
                self.r_min + (1.0 - self.r_min) * vis_prob[:, 0]
                if vis_prob is not None
                else torch.ones((bsz, self.num_parts), device=u.device, dtype=torch.float32)
            )
            return {
                "m_s": u_fp32[:, 0],
                "r_s": r_s_t1,
                "e_tm": torch.zeros((bsz, 1, n_tok), device=u.device, dtype=torch.float32),
                "alpha_tm": torch.ones((bsz, 1, n_tok), device=u.device, dtype=torch.float32),
                "g_tm": torch.ones((bsz, 1, n_tok), device=u.device, dtype=torch.float32),
                "s_tm": s,
                "vis_logits": vis_logits,
            }

        s_bar = s.mean(dim=1, keepdim=True)
        if self.use_voe_attn and u_hat_lofo is not None:
            u_hat_sg = u_hat_lofo.detach().float()
            u_hat_norm = self.ln_nf(u_hat_sg).float()
            if self.surprise_mode == "cosine":
                e_tm = (
                    1.0 - F.cosine_similarity(u_hat_norm, u_norm, dim=-1, eps=1e-12)
                ).clamp(min=0.0)
            else:
                diff = u_hat_norm - u_norm
                sq_err = (
                    (diff * diff).mean(dim=-1)
                    if self.surprise_mode == "rms"
                    else (diff * diff).sum(dim=-1)
                )
                e_tm = torch.sqrt(sq_err + 1e-12)
            gamma_plus = F.softplus(self.gamma_raw.float()) if voe_gamma_enabled else 0.0
            logits = s - gamma_plus * e_tm * torch.sigmoid(s_bar - s)
            beta_plus = F.softplus(self.beta_1_raw.float())
            sig_gate: Tensor | None = torch.sigmoid(self.beta_0.float() - beta_plus * e_tm)
            g_rel = self.r_min + (1.0 - self.r_min) * sig_gate
            g_blend = (
                self.g_min + (1.0 - self.g_min) * sig_gate
                if self.use_latent_completion
                else torch.ones_like(e_tm)
            )
            u_tilde = g_blend.unsqueeze(-1) * u_fp32 + (1.0 - g_blend.unsqueeze(-1)) * u_hat_sg
        else:
            e_tm = torch.zeros_like(s)
            logits = s
            u_tilde = u_fp32
            sig_gate = None
            g_rel = torch.ones_like(s)

        if vis_prob is not None:
            assert self.vis_attn_raw is not None
            vis_w = F.softplus(self.vis_attn_raw.float())
            logits = torch.cat(
                [logits[:, :, :1], logits[:, :, 1:] - vis_w * (1.0 - vis_prob.detach())],
                dim=2,
            )
            vis_rel = vis_prob.detach()
            rel_factor = sig_gate[:, :, 1:] * vis_rel if sig_gate is not None else vis_rel
            r_s = (self.r_min + (1.0 - self.r_min) * rel_factor).mean(dim=1)
        elif sig_gate is not None:
            r_s = g_rel[:, :, 1:].mean(dim=1)
        else:
            r_s = torch.ones((bsz, self.num_parts), device=u.device, dtype=torch.float32)

        alpha_tm = F.softmax(logits, dim=1)
        m_s = (alpha_tm.unsqueeze(-1) * u_tilde).sum(dim=1)
        if self.temporal_refiner is not None:
            m_s = self.temporal_refiner(u_tilde, m_s, logits)
        return {
            "m_s": m_s,
            "r_s": r_s,
            "e_tm": e_tm,
            "alpha_tm": alpha_tm,
            "g_tm": g_rel,
            "s_tm": s,
            "vis_logits": vis_logits,
        }
