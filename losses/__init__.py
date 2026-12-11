"""Loss functions and training schedule utilities for ELP-WM.

Pipeline role:
    Exports supervised Re-ID losses, self-supervised world-model and anchor
    losses, warmup schedule helpers, and the composite objective wrapper.
"""

from src.losses.reid_losses import (
    BatchHardTripletLoss,
    CosineCircleLoss,
    LabelSmoothedCrossEntropy,
)
from src.losses.wm_losses import (
    DenseAnchorLoss,
    ELPWMCompositeLoss,
    WorldModelTransitionLoss,
    get_lambda_wm,
    is_voe_gamma_active,
)

__all__ = [
    "BatchHardTripletLoss",
    "CosineCircleLoss",
    "DenseAnchorLoss",
    "ELPWMCompositeLoss",
    "LabelSmoothedCrossEntropy",
    "WorldModelTransitionLoss",
    "get_lambda_wm",
    "is_voe_gamma_active",
]
