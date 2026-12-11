"""Core tracklet metadata, frame sampling, and PyTorch Dataset for ELP-WM.

Pipeline role:
    Bridges raw benchmark tracklet records (MARS, iLIDS-VID, LS-VID, PRID-2011,
    CCVID, MEVID) and PyTorch DataLoader batches. Handles chronological restricted
    random frame sampling during training, uniform/all-frame sampling during
    evaluation, and image loading via pure PIL + PyTorch.
"""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Any, Callable, Sequence

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class TrackletRecord:
    """Immutable metadata record representing one person tracklet.

    Attributes:
        img_paths: Chronologically ordered paths to frame images on disk.
        pid: Person identity label (relabeled 0..N-1 for train; raw ID for eval).
        camid: Camera index (used only for eval gallery exclusion, never as model input).
        tracklet_id: Unique integer identifier for the tracklet.
        is_distractor: True for MARS background distractors (PID 0000).
        is_junk: True for MARS junk detections (PID 00-1 / < 0).
        outfit_id: Clothing/outfit identifier for CCVID/MEVID (-1 when unused).
    """

    img_paths: tuple[str, ...]
    pid: int
    camid: int
    tracklet_id: int
    is_distractor: bool = False
    is_junk: bool = False
    outfit_id: int = -1


def _randint_inclusive(rng: Any, low: int, high: int) -> int:
    """Draw an integer in [low, high] from Python Random, numpy Generator, or random."""
    if rng is None:
        return random.randint(low, high)
    if hasattr(rng, "integers"):
        return int(rng.integers(low, high + 1))
    return int(rng.randint(low, high))


def sample_frame_indices(
    num_frames: int,
    seq_len: int,
    training: bool = True,
    rng: Any = None,
) -> list[int]:
    """Sample ordered frame indices from a tracklet of length ``num_frames``.

    Inputs:
        num_frames: Total frames available in the tracklet (must be >= 1).
        seq_len: Desired number of sampled frames T (must be >= 1).
        training: If True, uses restricted random sampling across T equal
            chronological segments; if False, uses deterministic uniform stride.
        rng: Optional RNG (``random.Random`` or ``np.random.Generator``).

    Outputs:
        Monotonically non-decreasing list of ``seq_len`` valid frame indices in
        ``[0, num_frames - 1]``. Short tracklets (``num_frames < seq_len``) repeat
        frames in-order.
    """
    if num_frames <= 0:
        raise ValueError(f"num_frames must be >= 1, got {num_frames}")
    if seq_len <= 0:
        raise ValueError(f"seq_len must be >= 1, got {seq_len}")

    if num_frames < seq_len:
        return [min(num_frames - 1, (i * num_frames) // seq_len) for i in range(seq_len)]

    if training:
        indices: list[int] = []
        for i in range(seq_len):
            start = (i * num_frames) // seq_len
            end = ((i + 1) * num_frames) // seq_len - 1
            indices.append(_randint_inclusive(rng, start, max(start, end)))
        return indices

    if seq_len == 1:
        return [num_frames // 2]
    return [
        min(num_frames - 1, int(round(i * (num_frames - 1) / (seq_len - 1))))
        for i in range(seq_len)
    ]


class TrackletDataset(Dataset):
    """PyTorch Dataset returning training clips or evaluation tracklets.

    Inputs:
        records: Sequence of ``TrackletRecord`` instances.
        seq_len: Number of frames per sampled clip (or ``None`` for all frames
            during evaluation).
        transform: Callable mapping a list of PIL RGB images to either the
            training dict (``SinglePassClipTransform``) or ``[T, 3, H, W]``
            tensor (``EvalClipTransform``). Defaults are created when ``None``.
        training: Selects training vs. evaluation dict output and sampling mode.
        seed: Random seed for frame sampling.
        eval_all_frames: When True (or when ``seq_len is None`` during eval),
            loads every frame of each tracklet without subsampling.

    Outputs:
        Training item dict with keys ``x_clean``, ``x_aug``, ``context_mask``,
        ``target_mask``, ``m_valid``, ``patch_valid``, ``mode_id``, ``pid``,
        ``camid``; or eval item dict with keys ``frames``, ``pid``, ``camid``,
        ``tracklet_id``, ``is_distractor``, ``is_junk``, ``outfit_id``.
    """

    def __init__(
        self,
        records: Sequence[TrackletRecord],
        seq_len: int | None = 4,
        transform: Callable[[list[Image.Image]], Any] | None = None,
        training: bool = True,
        seed: int = 42,
        eval_all_frames: bool = False,
    ) -> None:
        self.records = list(records)
        self.seq_len = seq_len
        self.training = training
        self.eval_all_frames = eval_all_frames or (seq_len is None)
        self.rng = random.Random(seed)
        self.pids = [r.pid for r in self.records]

        if self.training and self.seq_len is None:
            raise ValueError("seq_len must be an integer >= 1 when training=True.")

        if transform is None:
            if self.training:
                from .transforms import SinglePassClipTransform

                self.transform: Callable[[list[Image.Image]], Any] = (
                    SinglePassClipTransform(seed=seed)
                )
            else:
                from .transforms import EvalClipTransform

                self.transform = EvalClipTransform()
        else:
            self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def _load_images(self, paths: Sequence[str], indices: Sequence[int]) -> list[Image.Image]:
        frames: list[Image.Image] = []
        for idx in indices:
            with Image.open(paths[idx]) as img:
                frames.append(img.convert("RGB"))
        return frames

    def __getitem__(self, index: int) -> dict[str, Any]:
        rec = self.records[index]
        num_frames = len(rec.img_paths)
        if not self.training and self.eval_all_frames:
            indices = list(range(num_frames))
        else:
            assert self.seq_len is not None
            indices = sample_frame_indices(
                num_frames=num_frames,
                seq_len=self.seq_len,
                training=self.training,
                rng=self.rng,
            )

        frames = self._load_images(rec.img_paths, indices)
        transformed = self.transform(frames)

        if self.training:
            out = dict(transformed)
            out["pid"] = int(rec.pid)
            out["camid"] = int(rec.camid)
            return out

        return {
            "frames": transformed,
            "pid": int(rec.pid),
            "camid": int(rec.camid),
            "tracklet_id": int(rec.tracklet_id),
            "is_distractor": bool(rec.is_distractor),
            "is_junk": bool(rec.is_junk),
            "outfit_id": int(rec.outfit_id),
        }
