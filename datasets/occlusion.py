"""Cross-identity copy-paste occlusion synthesis for training clips.

Pipeline role:
    Pastes realistic person crops from another identity (pid != pid[b]) onto
    augmented training clips in persistent or transient regimes, updating
    `patch_valid`, `stripe_visible`, and Part-Stripe `m_valid` while strictly
    preserving clean Frame-Split target frames.
"""

from __future__ import annotations

import math
import random
from typing import Any

import torch
from torch import Tensor

from src.datasets.masking import compute_erased_patch_masks


def _sample_copypaste_box(
    h: int,
    w: int,
    scale: tuple[float, float],
    ratio: tuple[float, float],
) -> tuple[int, int, int, int] | None:
    """Sample `(top, left, eh, ew)` matching area `scale` and aspect `ratio`."""
    area = float(h * w)
    log_r_min, log_r_max = math.log(ratio[0]), math.log(ratio[1])
    for _ in range(10):
        target_area = (scale[0] + (scale[1] - scale[0]) * random.random()) * area
        aspect = math.exp(log_r_min + (log_r_max - log_r_min) * random.random())
        eh = int(round(math.sqrt(target_area * aspect)))
        ew = int(round(math.sqrt(target_area / aspect)))
        if 0 < eh <= h and 0 < ew <= w:
            top = random.randint(0, h - eh)
            left = random.randint(0, w - ew)
            return top, left, eh, ew
    return None


def _mode_at(mode_id: Any, idx: int) -> int | None:
    if mode_id is None:
        return None
    val = mode_id[idx]
    return int(val.item()) if isinstance(val, Tensor) else int(val)


def apply_batch_copypaste_occlusion(
    data: dict[str, Any],
    stride: int = 12,
    img_size: tuple[int, int] = (256, 128),
    p_copypaste: float = 0.5,
    persistent_prob: float = 0.5,
    scale: tuple[float, float] = (0.08, 0.35),
    ratio: tuple[float, float] = (0.4, 2.5),
) -> dict[str, Any]:
    """Apply cross-identity persistent/transient copy-paste occlusion to a batch.

    Inputs:
        data: Batch dict with `x_aug` `[B, T, 3, H, W]`, `pids`/`pid`, and optional
            `x_clean`, `patch_valid`, `stripe_visible`, `m_valid`, `target_mask`, `mode_id`.
    Outputs:
        Updated batch dict with occluded `x_aug`, `patch_valid`, `stripe_visible`,
        and `m_valid` (if present in `data`).
    """
    if p_copypaste <= 0.0:
        return data
    x_aug_orig: Tensor = data["x_aug"]
    bsz, seq_len, _, h_img, w_img = x_aug_orig.shape
    pids_raw = data.get("pids", data.get("pid"))
    if bsz < 2 or pids_raw is None:
        return data
    pids = pids_raw if isinstance(pids_raw, Tensor) else torch.as_tensor(pids_raw, device=x_aug_orig.device)

    x_aug = x_aug_orig.clone()
    x_clean: Tensor = data.get("x_clean", x_aug)
    eff_size = (h_img, w_img)
    h_p, w_p = (eff_size[0] - 16) // stride + 1, (eff_size[1] - 16) // stride + 1

    pv_in = data.get("patch_valid")
    patch_valid = pv_in.clone() if pv_in is not None else torch.ones((bsz, seq_len, h_p * w_p), dtype=torch.bool, device=x_aug.device)
    sv_in = data.get("stripe_visible")
    stripe_visible = sv_in.clone() if sv_in is not None else torch.ones((bsz, seq_len, 4), dtype=torch.float32, device=x_aug.device)
    m_valid = data["m_valid"].clone() if data.get("m_valid") is not None else None
    target_mask: Tensor | None = data.get("target_mask")
    mode_id = data.get("mode_id")

    for b in range(bsz):
        if torch.rand(()).item() >= p_copypaste:
            continue
        donors = (pids != pids[b]).nonzero(as_tuple=True)[0]
        if donors.numel() == 0:
            continue
        donor_b = int(donors[torch.randint(0, donors.numel(), ()).item()].item())

        clip_mode = _mode_at(mode_id, b)
        if clip_mode in (0, 1) and target_mask is not None:
            eligible = [t for t in range(seq_len) if not bool(target_mask[b, t].any().item())]
        else:
            eligible = list(range(seq_len))
        if not eligible:
            continue

        if torch.rand(()).item() < persistent_prob:
            shared_box = _sample_copypaste_box(h_img, w_img, scale, ratio)
            if shared_box is None:
                continue
            frame_boxes = [(t, shared_box) for t in eligible]
        else:
            k = random.randint(1, max(1, len(eligible) // 2))
            frame_boxes = [
                (t, box)
                for t in sorted(random.sample(eligible, k))
                if (box := _sample_copypaste_box(h_img, w_img, scale, ratio)) is not None
            ]

        for t, (top, left, eh, ew) in frame_boxes:
            src_t = int(torch.randint(0, seq_len, ()).item())
            patch = x_clean[donor_b, src_t, :, top : top + eh, left : left + ew]
            x_aug[b, t, :, top : top + eh, left : left + ew] = patch.to(device=x_aug.device, dtype=x_aug.dtype)
            v_patch, stripe_erased = compute_erased_patch_masks((top, left, eh, ew), stride=stride, img_size=eff_size)
            v_patch = v_patch.to(x_aug.device)
            stripe_erased = stripe_erased.to(x_aug.device)
            patch_valid[b, t] &= v_patch
            stripe_visible[b, t] *= (~stripe_erased).float()
            if m_valid is not None and (clip_mode is None or clip_mode == 2):
                m_valid[b, t, 1:] &= ~stripe_erased

    out: dict[str, Any] = {**data, "x_aug": x_aug, "patch_valid": patch_valid, "stripe_visible": stripe_visible}
    if m_valid is not None:
        out["m_valid"] = m_valid
    return out
