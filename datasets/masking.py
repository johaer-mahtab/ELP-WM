"""Clip-level masking regimes and exact erased-patch mask geometry for ELP-WM.

Pipeline role:
    Generates the 40% Past-to-Future / 30% Random-LOFO / 30% Part-Stripe
    context/target token masks before augmentation routing, and computes exact
    16x16 pixel-to-patch intersection masks for RandomErasing validity tracking.
"""

from __future__ import annotations

import random
from typing import Any

import torch
from torch import Tensor

_MODE_NAMES = ("p2f", "lofo", "part_stripe")


def _rand_float(rng: Any) -> float:
    if rng is None:
        return random.random()
    if hasattr(rng, "random"):
        return float(rng.random())
    return float(random.random())


def _randint(rng: Any, low: int, high: int) -> int:
    if rng is None:
        return random.randint(low, high)
    if hasattr(rng, "integers"):
        return int(rng.integers(low, high + 1))
    return int(rng.randint(low, high))


def _sample_without_replacement(rng: Any, population: list[int], k: int) -> list[int]:
    if rng is None:
        return random.sample(population, k)
    if hasattr(rng, "sample"):
        return [int(x) for x in rng.sample(population, k)]
    chosen = rng.choice(population, size=k, replace=False)
    return [int(x) for x in chosen]


def _choose_mode(mode_probs: tuple[float, float, float], rng: Any) -> int:
    total = sum(mode_probs)
    if total <= 0:
        raise ValueError(f"mode_probs must sum to > 0, got {mode_probs}")
    u = _rand_float(rng) * total
    cum = 0.0
    for idx, prob in enumerate(mode_probs):
        cum += prob
        if u <= cum or idx == len(mode_probs) - 1:
            return idx
    return len(mode_probs) - 1


def sample_clip_masks(
    seq_len: int,
    mode_probs: tuple[float, float, float] = (0.4, 0.3, 0.3),
    rng: Any = None,
) -> dict[str, Any]:
    """Sample clip-level context/target masks for one of three ELP-WM regimes.

    Inputs:
        seq_len: Number of frames T in the clip (T >= 1).
        mode_probs: Sampling probabilities for ``(p2f, lofo, part_stripe)``.
        rng: Optional RNG (``random.Random`` or ``np.random.Generator``).

    Outputs:
        Dict with keys:
            - ``context_mask``: ``BoolTensor[T, 5]``
            - ``target_mask``: ``BoolTensor[T, 5]``
            - ``mode_name``: ``"p2f" | "lofo" | "part_stripe"``
            - ``mode_id``: ``0 | 1 | 2``
            - ``context_frames``: sorted ``list[int]``
            - ``target_frames``: sorted ``list[int]``
    """
    if seq_len < 1:
        raise ValueError(f"seq_len must be >= 1, got {seq_len}")

    mode_id = _choose_mode(mode_probs, rng)
    mode_name = _MODE_NAMES[mode_id]
    context_mask = torch.zeros((seq_len, 5), dtype=torch.bool)
    target_mask = torch.zeros((seq_len, 5), dtype=torch.bool)

    if mode_id == 0:  # Past-to-Future
        if seq_len == 1:
            context_mask[0, :] = True
            context_frames, target_frames = [0], []
        else:
            tau_c = _randint(rng, 1, seq_len - 1)
            context_frames = list(range(0, tau_c))
            target_frames = list(range(tau_c, seq_len))
            context_mask[context_frames, :] = True
            target_mask[target_frames, :] = True

    elif mode_id == 1:  # Random / LOFO frame masking (t=0 explicitly eligible)
        if seq_len == 1:
            context_mask[0, :] = True
            context_frames, target_frames = [0], []
        else:
            max_k = max(1, seq_len // 2)
            k = _randint(rng, 1, max_k)
            target_frames = sorted(_sample_without_replacement(rng, list(range(seq_len)), k))
            target_set = set(target_frames)
            context_frames = [t for t in range(seq_len) if t not in target_set]
            context_mask[context_frames, :] = True
            target_mask[target_frames, :] = True

    else:  # Multi-Frame Part-Stripe masking
        num_stripes = _randint(rng, 1, 2)
        stripes = _sample_without_replacement(rng, [1, 2, 3, 4], num_stripes)
        if seq_len < 2:
            target_frames = [0]
        else:
            k_frames = _randint(rng, 2, seq_len)
            target_frames = sorted(
                _sample_without_replacement(rng, list(range(seq_len)), k_frames)
            )
        for t in target_frames:
            for s in stripes:
                target_mask[t, s] = True
        context_mask = ~target_mask
        context_frames = [t for t in range(seq_len) if bool(context_mask[t].any())]

    return {
        "context_mask": context_mask,
        "target_mask": target_mask,
        "mode_name": mode_name,
        "mode_id": mode_id,
        "context_frames": context_frames,
        "target_frames": target_frames,
    }


def get_stripe_row_slices(stride: int, h_p: int | None = None) -> tuple[tuple[int, int], ...]:
    """Return the 4 contiguous patch-row slices corresponding to body stripes 1..4."""
    if stride == 12 and (h_p is None or h_p == 21):
        return ((0, 5), (5, 10), (10, 16), (16, 21))
    if stride == 16 and (h_p is None or h_p == 16):
        return ((0, 4), (4, 8), (8, 12), (12, 16))
    if h_p is None:
        raise ValueError(f"Unsupported stride={stride} without explicit h_p.")
    bounds = [round(i * h_p / 4) for i in range(5)]
    return tuple((bounds[i], bounds[i + 1]) for i in range(4))


def compute_erased_patch_masks(
    erased_box: tuple[int, int, int, int] | None,
    stride: int = 12,
    img_size: tuple[int, int] = (256, 128),
) -> tuple[Tensor, Tensor]:
    """Compute exact 16x16 patch and body-stripe overlap masks for an erased box.

    Inputs:
        erased_box: ``(top, left, height, width)`` in pixels, or ``None`` if no
            erasing was applied on the frame.
        stride: Patch extraction stride (12 -> 21x10=210 patches; 16 -> 16x8=128).
        img_size: Spatial image dimensions ``(H, W)``.

    Outputs:
        Tuple ``(v_patch, stripe_erased)`` where:
            - ``v_patch``: ``BoolTensor[N_p]``, True iff ``erased_patch_fraction == 0``.
            - ``stripe_erased``: ``BoolTensor[4]``, True iff any patch in stripe s
              has ``erased_patch_fraction > 0``.
    """
    h_img, w_img = img_size
    patch_size = 16
    h_p = (h_img - patch_size) // stride + 1
    w_p = (w_img - patch_size) // stride + 1
    n_p = h_p * w_p

    if erased_box is None or erased_box[2] <= 0 or erased_box[3] <= 0:
        return torch.ones(n_p, dtype=torch.bool), torch.zeros(4, dtype=torch.bool)

    ey1, ex1, eh, ew = erased_box
    ey2 = ey1 + eh
    ex2 = ex1 + ew

    rows = torch.arange(h_p, dtype=torch.long) * stride
    cols = torch.arange(w_p, dtype=torch.long) * stride

    py1 = rows[:, None]
    py2 = py1 + patch_size
    px1 = cols[None, :]
    px2 = px1 + patch_size

    inter_y = (torch.minimum(py2, torch.tensor(ey2)) - torch.maximum(py1, torch.tensor(ey1))).clamp(min=0)
    inter_x = (torch.minimum(px2, torch.tensor(ex2)) - torch.maximum(px1, torch.tensor(ex1))).clamp(min=0)

    erased_area = inter_y * inter_x  # [H_p, W_p]
    v_grid = erased_area == 0
    v_patch = v_grid.reshape(n_p)

    stripe_slices = get_stripe_row_slices(stride=stride, h_p=h_p)
    stripe_erased = torch.tensor(
        [bool((~v_grid[r0:r1, :]).any().item()) for r0, r1 in stripe_slices],
        dtype=torch.bool,
    )
    return v_patch, stripe_erased
