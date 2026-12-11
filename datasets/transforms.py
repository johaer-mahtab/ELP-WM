"""Pure PyTorch + PIL single-pass clip augmentation and evaluation transforms.

Pipeline role:
    Implements ELP-WM's shared geometric base transform (X_clean) and mode-routed
    single-pass augmentation routing (X_aug) using vectorized PyTorch tensor ops
    (zero torchvision dependency). Frame-Split clips (70%) keep target frames
    bit-exact equal to X_clean while perturbing context frames; Part-Stripe
    clips (30%) apply clip-consistent jitter + RandomErasing and mask
    overlapping target stripes in m_valid.
"""

from __future__ import annotations

import math
import random
from typing import Any, Sequence

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch import Tensor

from .masking import compute_erased_patch_masks, sample_clip_masks


def _pil_to_unit_tensor(img: Image.Image, h: int, w: int) -> Tensor:
    """Convert a PIL image to a `[3, H, W]` float32 tensor in `[0, 1]`."""
    out = img if img.mode == "RGB" else img.convert("RGB")
    if out.size != (w, h):
        out = out.resize((w, h), resample=Image.Resampling.BILINEAR)
    arr = np.asarray(out, dtype=np.uint8)
    return torch.from_numpy(arr.copy()).permute(2, 0, 1).float().div_(255.0)


def _sample_jitter_params(
    rng: Any,
    brightness: float = 0.2,
    contrast: float = 0.2,
    saturation: float = 0.2,
    hue: float = 0.1,
) -> tuple[float, float, float, float, list[int]]:
    def _u(low: float, high: float) -> float:
        return low + (high - low) * rng.random()

    b = _u(max(0.0, 1.0 - brightness), 1.0 + brightness)
    c = _u(max(0.0, 1.0 - contrast), 1.0 + contrast)
    s = _u(max(0.0, 1.0 - saturation), 1.0 + saturation)
    h = _u(-hue, hue)
    order = [0, 1, 2, 3]
    rng.shuffle(order)
    return (b, c, s, h, order)


def _hue_matrix(h: float, device: torch.device, dtype: torch.dtype) -> Tensor:
    """3x3 RGB rotation matrix around the gray axis `(1, 1, 1)/sqrt(3)`."""
    theta = 2.0 * math.pi * h
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    k = 1.0 / 3.0
    s3 = math.sqrt(1.0 / 3.0)
    a = k * (1.0 - cos_t)
    b = s3 * sin_t
    return torch.tensor(
        [
            [cos_t + a, a - b, a + b],
            [a + b, cos_t + a, a - b],
            [a - b, a + b, cos_t + a],
        ],
        device=device,
        dtype=dtype,
    )


def _apply_tensor_color_jitter(
    t: Tensor, params: tuple[float, float, float, float, list[int]]
) -> Tensor:
    """Apply brightness/contrast/saturation/hue jitter on `[..., 3, H, W]` in `[0, 1]`."""
    b, c, s, h, order = params
    out = t
    for op in order:
        if op == 0:
            out = (out * b).clamp(0.0, 1.0)
        elif op == 1:
            mean = out.mean(dim=(-2, -1), keepdim=True)
            out = ((out - mean) * c + mean).clamp(0.0, 1.0)
        elif op == 2:
            luma = (
                out[..., 0:1, :, :] * 0.2989
                + out[..., 1:2, :, :] * 0.5870
                + out[..., 2:3, :, :] * 0.1140
            )
            out = (out * s + luma * (1.0 - s)).clamp(0.0, 1.0)
        elif op == 3 and abs(h) > 1e-6:
            mat = _hue_matrix(h, out.device, out.dtype)
            out = torch.einsum("ij,...jhw->...ihw", mat, out).clamp(0.0, 1.0)
    return out


def _random_erasing(
    tensor: Tensor,
    p: float,
    rng: Any,
    scale: tuple[float, float] = (0.02, 0.4),
    ratio: tuple[float, float] = (0.3, 3.33),
    fill_value: float = 0.0,
) -> tuple[Tensor, tuple[int, int, int, int] | None]:
    if rng.random() >= p:
        return tensor, None
    _, h, w = tensor.shape
    area = float(h * w)
    log_r_min, log_r_max = math.log(ratio[0]), math.log(ratio[1])

    for _ in range(10):
        target_area = (scale[0] + (scale[1] - scale[0]) * rng.random()) * area
        aspect = math.exp(log_r_min + (log_r_max - log_r_min) * rng.random())
        eh = int(round(math.sqrt(target_area * aspect)))
        ew = int(round(math.sqrt(target_area / aspect)))
        if 0 < eh <= h and 0 < ew <= w:
            top = rng.randint(0, h - eh)
            left = rng.randint(0, w - ew)
            erased = tensor.clone()
            erased[:, top : top + eh, left : left + ew] = fill_value
            return erased, (top, left, eh, ew)
    return tensor, None


class EvalClipTransform:
    """Deterministic resize and normalization transform for evaluation tracklets.

    Inputs:
        img_size: Target ``(H, W)`` spatial dimensions.
        norm_mean: Per-channel RGB normalization mean.
        norm_std: Per-channel RGB normalization standard deviation.

    Outputs:
        Float tensor of shape ``[T, 3, H, W]``.
    """

    def __init__(
        self,
        img_size: tuple[int, int] = (256, 128),
        norm_mean: tuple[float, float, float] = (0.5, 0.5, 0.5),
        norm_std: tuple[float, float, float] = (0.5, 0.5, 0.5),
    ) -> None:
        self.img_size = img_size
        self.mean = torch.tensor(norm_mean, dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor(norm_std, dtype=torch.float32).view(1, 3, 1, 1)

    def __call__(self, frames: Sequence[Image.Image]) -> Tensor:
        h, w = self.img_size
        unit = torch.stack([_pil_to_unit_tensor(img, h, w) for img in frames], dim=0)
        return (unit - self.mean) / self.std


class SinglePassClipTransform:
    """Single-pass spatial base + mode-routed asymmetric/consistent clip transform.

    Inputs:
        img_size: Target ``(H, W)`` image dimensions.
        stride: ViT patch stride (12 or 16) for exact patch/stripe erasure masks.
        mode_probs: Sampling probabilities for ``(p2f, lofo, part_stripe)``.
        asymmetric_color_jitter: If True (ELP-WM A3/A4), Frame-Split clips perturb
            only context frames and leave target frames bit-exact equal to X_clean.
            If False (A2 baseline), applies clip-consistent jitter + erasing across
            all frames and masks erased targets from m_valid.
        p_flip, pad, p_jitter_fs, p_jitter_ps, p_erase, norm_mean, norm_std, seed.

    Outputs:
        Dict with ``x_clean``, ``x_aug``, ``context_mask``, ``target_mask``,
        ``m_valid``, ``patch_valid``, ``stripe_visible``, and ``mode_id``.
    """

    def __init__(
        self,
        img_size: tuple[int, int] = (256, 128),
        stride: int = 12,
        mode_probs: tuple[float, float, float] = (0.4, 0.3, 0.3),
        asymmetric_color_jitter: bool = True,
        p_flip: float = 0.5,
        pad: int = 10,
        p_jitter_fs: float = 0.7,
        p_jitter_ps: float = 0.5,
        p_erase: float = 0.5,
        color_jitter_hue: float = 0.1,
        norm_mean: tuple[float, float, float] = (0.5, 0.5, 0.5),
        norm_std: tuple[float, float, float] = (0.5, 0.5, 0.5),
        seed: int | None = None,
    ) -> None:
        self.img_size = img_size
        self.stride = stride
        self.mode_probs = mode_probs
        self.asymmetric_color_jitter = asymmetric_color_jitter
        self.p_flip = p_flip
        self.pad = pad
        self.p_jitter_fs = p_jitter_fs
        self.p_jitter_ps = p_jitter_ps
        self.p_erase = p_erase
        self.color_jitter_hue = float(color_jitter_hue)
        self.mean = torch.tensor(norm_mean, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(norm_std, dtype=torch.float32).view(3, 1, 1)
        self.rng = random.Random(seed)

    def _spatial_base(
        self, frames: Sequence[Image.Image], rng: random.Random
    ) -> Tensor:
        h, w = self.img_size
        unit = torch.stack([_pil_to_unit_tensor(img, h, w) for img in frames], dim=0)
        if rng.random() < self.p_flip:
            unit = torch.flip(unit, dims=(-1,))
        if self.pad > 0:
            top = rng.randint(0, 2 * self.pad)
            left = rng.randint(0, 2 * self.pad)
            padded = F.pad(unit, (self.pad, self.pad, self.pad, self.pad), value=0.0)
            unit = padded[:, :, top : top + h, left : left + w]
        return unit

    def __call__(
        self, frames: Sequence[Image.Image], rng: random.Random | None = None
    ) -> dict[str, Any]:
        active_rng = self.rng if rng is None else rng
        t_len = len(frames)
        clean_unit = self._spatial_base(frames, active_rng)
        x_clean = (clean_unit - self.mean.unsqueeze(0)) / self.std.unsqueeze(0)

        mask_info = sample_clip_masks(
            seq_len=t_len, mode_probs=self.mode_probs, rng=active_rng
        )
        context_mask: Tensor = mask_info["context_mask"]
        target_mask: Tensor = mask_info["target_mask"]
        mode_id: int = mask_info["mode_id"]
        target_set = set(mask_info["target_frames"])
        m_valid = target_mask.clone()

        x_aug_list: list[Tensor] = []
        patch_valid_list: list[Tensor] = []
        stripe_vis_list: list[Tensor] = []

        if mode_id in (0, 1) and self.asymmetric_color_jitter:
            # 70% Frame-Split asymmetric routing: perturb context only, targets stay exact.
            for t in range(t_len):
                if t in target_set:
                    x_aug_list.append(x_clean[t].clone())
                    erased_box = None
                else:
                    unit_t = clean_unit[t]
                    if active_rng.random() < self.p_jitter_fs:
                        jitter = _sample_jitter_params(active_rng, hue=self.color_jitter_hue)
                        unit_t = _apply_tensor_color_jitter(unit_t, jitter)
                    t_tensor = (unit_t - self.mean) / self.std
                    t_tensor, erased_box = _random_erasing(t_tensor, p=self.p_erase, rng=active_rng)
                    x_aug_list.append(t_tensor)
                v_patch, stripe_erased = compute_erased_patch_masks(
                    erased_box, stride=self.stride, img_size=self.img_size
                )
                patch_valid_list.append(v_patch)
                stripe_vis_list.append((~stripe_erased).float())
        else:
            # 30% Part-Stripe OR A2 baseline: clip-consistent jitter across all frames.
            p_jit = self.p_jitter_ps if mode_id == 2 else self.p_jitter_fs
            if active_rng.random() < p_jit:
                jitter = _sample_jitter_params(active_rng, hue=self.color_jitter_hue)
                jit_unit = _apply_tensor_color_jitter(clean_unit, jitter)
            else:
                jit_unit = clean_unit
            norm_aug = (jit_unit - self.mean.unsqueeze(0)) / self.std.unsqueeze(0)
            for t in range(t_len):
                t_tensor, erased_box = _random_erasing(norm_aug[t], p=self.p_erase, rng=active_rng)
                x_aug_list.append(t_tensor)
                v_patch, stripe_erased = compute_erased_patch_masks(
                    erased_box, stride=self.stride, img_size=self.img_size
                )
                patch_valid_list.append(v_patch)
                stripe_vis_list.append((~stripe_erased).float())
                if bool(stripe_erased.any()):
                    for s in range(4):
                        if bool(stripe_erased[s]):
                            m_valid[t, s + 1] = False
                    if mode_id != 2:
                        m_valid[t, 0] = False

        return {
            "x_clean": x_clean,
            "x_aug": torch.stack(x_aug_list, dim=0),
            "context_mask": context_mask,
            "target_mask": target_mask,
            "m_valid": m_valid,
            "patch_valid": torch.stack(patch_valid_list, dim=0),
            "stripe_visible": torch.stack(stripe_vis_list, dim=0),
            "mode_id": mode_id,
        }
