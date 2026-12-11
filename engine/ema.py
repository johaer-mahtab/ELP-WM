"""Exponential Moving Average (EMA) shadow weights for ELP-WM training.

Inputs:
    - Live trainable `nn.Module` (e.g., `ELPWMModel`) and decay factor in (0, 1).
Outputs:
    - Anchor-free frozen shadow copy (`self.module`) updated each training step,
      plus serializable `state_dict` / `load_state_dict` for checkpoint resume.
Pipeline role:
    Maintains smoothed model parameters and floating-point buffers for validation
    and best-checkpoint export without duplicating the frozen 64.5M anchor.
"""

from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn as nn


class ModelEMA:
    """Exponential moving average tracker with anchor-free shadow evaluation."""

    def __init__(self, model: nn.Module, decay: float = 0.99) -> None:
        decay_val = float(decay)
        if not (0.0 < decay_val < 1.0):
            raise ValueError(f"EMA decay must be in (0.0, 1.0), got {decay!r}.")
        self.decay = decay_val
        self.num_updates = 0
        self.module = copy.deepcopy(model).eval()
        if hasattr(self.module, "drop_anchor"):
            self.module.drop_anchor()
        self.module.requires_grad_(False)

    def update(self, model: nn.Module) -> None:
        """Blend online model parameters and buffers into the EMA shadow copy."""
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        with torch.no_grad():
            for ema_p, src_p in zip(self.module.parameters(), model.parameters()):
                ema_p.mul_(d).add_(
                    src_p.detach().to(device=ema_p.device, dtype=ema_p.dtype),
                    alpha=1.0 - d,
                )
            for ema_b, src_b in zip(self.module.buffers(), model.buffers()):
                if ema_b.is_floating_point():
                    ema_b.mul_(d).add_(
                        src_b.detach().to(device=ema_b.device, dtype=ema_b.dtype),
                        alpha=1.0 - d,
                    )
                else:
                    ema_b.copy_(src_b.detach().to(device=ema_b.device))

    def state_dict(self) -> dict[str, Any]:
        """Serialize EMA decay, step count, and shadow module state."""
        return {
            "decay": self.decay,
            "num_updates": self.num_updates,
            "module": self.module.state_dict(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore EMA decay, step count, and shadow module state."""
        self.decay = float(state.get("decay", self.decay))
        self.num_updates = int(state.get("num_updates", 0))
        self.module.load_state_dict(state["module"])
        self.module.eval()
        self.module.requires_grad_(False)
