"""Identity-balanced PK-T batch sampler for video person Re-ID.

Pipeline role:
    Groups dataset indices into P*K mini-batches where each batch contains P
    distinct person identities and K clips per identity (sampling with
    replacement when an identity has fewer than K tracklets).
"""

from __future__ import annotations

from collections import defaultdict
import random
from typing import Any, Iterator, Sequence

from torch.utils.data import Sampler


def _extract_pids(data_source: Any) -> list[int]:
    """Extract per-item integer person IDs from a dataset or record sequence."""
    if hasattr(data_source, "pids"):
        return [int(p) for p in data_source.pids]
    if hasattr(data_source, "records"):
        return [int(r.pid) for r in data_source.records]
    if isinstance(data_source, Sequence):
        pids: list[int] = []
        for item in data_source:
            if hasattr(item, "pid"):
                pids.append(int(item.pid))
            elif isinstance(item, dict) and "pid" in item:
                pids.append(int(item["pid"]))
            else:
                raise TypeError("Sequence elements must have .pid attribute or 'pid' key.")
        return pids
    raise TypeError("data_source must expose .pids, .records, or be a sequence of records.")


def _extract_camids(data_source: Any) -> list[int] | None:
    """Extract per-item integer camera IDs if available, else return None."""
    if hasattr(data_source, "camids"):
        return [int(c) for c in data_source.camids]
    items = data_source.records if hasattr(data_source, "records") else data_source
    if not isinstance(items, Sequence):
        return None
    camids: list[int] = []
    for item in items:
        val = getattr(item, "camid", item.get("camid") if isinstance(item, dict) else None)
        if val is None:
            return None
        camids.append(int(val))
    return camids


class PKTSampler(Sampler[int]):
    """Identity-balanced P-identities x K-clips sampler for PK-T training.

    Inputs:
        data_source: ``TrackletDataset`` or sequence of ``TrackletRecord`` items.
        p_identities: Number of distinct person IDs P per mini-batch.
        k_clips: Number of tracklet clips K per person ID per mini-batch.
        seed: Base random seed combined with ``epoch`` for reproducible shuffling.
        camera_balanced: If True and camera IDs exist, balance cameras per chunk.
        repeats: Number of full identity-chunk passes generated per epoch (>= 1).

    Outputs:
        Yields flat dataset indices organized into contiguous ``P * K`` batches.
    """

    def __init__(
        self,
        data_source: Any,
        p_identities: int = 8,
        k_clips: int = 4,
        seed: int = 42,
        camera_balanced: bool = False,
        repeats: int = 1,
    ) -> None:
        super().__init__()
        if p_identities <= 0 or k_clips <= 0:
            raise ValueError("p_identities and k_clips must be positive integers.")
        if repeats < 1:
            raise ValueError(f"repeats must be >= 1, got {repeats}")
        self.data_source = data_source
        self.p_identities = int(p_identities)
        self.k_clips = int(k_clips)
        self.batch_size = self.p_identities * self.k_clips
        self.seed = int(seed)
        self.camera_balanced = bool(camera_balanced)
        self.repeats = int(repeats)
        self.epoch = 0

        pids = _extract_pids(data_source)
        self.pid_to_indices: dict[int, list[int]] = defaultdict(list)
        for idx, pid in enumerate(pids):
            self.pid_to_indices[pid].append(idx)

        camids = _extract_camids(data_source)
        self.pid_cam_to_indices: dict[int, dict[int, list[int]]] | None = None
        if camids is not None and len(camids) == len(pids):
            cam_map: dict[int, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
            for idx, (pid, camid) in enumerate(zip(pids, camids)):
                cam_map[pid][camid].append(idx)
            self.pid_cam_to_indices = cam_map

        self.pids = sorted(self.pid_to_indices.keys())
        if len(self.pids) < self.p_identities:
            raise ValueError(f"Need >= P={self.p_identities} pids, found {len(self.pids)}.")

        self._indices: list[int] = []
        self.set_epoch(0)

    def _build_camera_balanced_chunks(self, pid: int, rng: random.Random) -> list[list[int]]:
        """Build k-sized chunks for ``pid`` by cycling or interleaving camera buckets."""
        assert self.pid_cam_to_indices is not None
        cam_map = self.pid_cam_to_indices[pid]
        cams = sorted(cam_map.keys())
        rng.shuffle(cams)
        buckets = [list(cam_map[cam]) for cam in cams]
        for bucket in buckets:
            rng.shuffle(bucket)

        if len(self.pid_to_indices[pid]) < self.k_clips:
            n_c = len(buckets)
            chunk = [buckets[i % n_c][(i // n_c) % len(buckets[i % n_c])] for i in range(self.k_clips)]
            rng.shuffle(chunk)
            return [chunk]

        max_len = max(len(b) for b in buckets)
        interleaved = [b[i] for i in range(max_len) for b in buckets if i < len(b)]
        return [
            interleaved[i : i + self.k_clips]
            for i in range(0, len(interleaved) - self.k_clips + 1, self.k_clips)
        ]

    def set_epoch(self, epoch: int) -> None:
        """Rebuild the deterministic epoch index schedule for ``epoch``."""
        self.epoch = int(epoch)
        rng = random.Random(self.seed + self.epoch)
        use_cam_bal = self.camera_balanced and self.pid_cam_to_indices is not None
        flat_indices: list[int] = []

        for _ in range(self.repeats):
            batch_idxs_per_pid: dict[int, list[list[int]]] = {}
            for pid in self.pids:
                if use_cam_bal:
                    batch_idxs_per_pid[pid] = self._build_camera_balanced_chunks(pid, rng)
                else:
                    idxs = list(self.pid_to_indices[pid])
                    rng.shuffle(idxs)
                    if len(idxs) < self.k_clips:
                        # Sample with replacement when an ID has fewer than K tracklets.
                        batch_idxs_per_pid[pid] = [rng.choices(idxs, k=self.k_clips)]
                    else:
                        batch_idxs_per_pid[pid] = [
                            idxs[i : i + self.k_clips]
                            for i in range(0, len(idxs) - self.k_clips + 1, self.k_clips)
                        ]

            avail_pids = list(self.pids)
            while len(avail_pids) >= self.p_identities:
                selected_pids = rng.sample(avail_pids, self.p_identities)
                for pid in selected_pids:
                    flat_indices.extend(batch_idxs_per_pid[pid].pop(0))
                    if not batch_idxs_per_pid[pid]:
                        avail_pids.remove(pid)

        self._indices = flat_indices

    def __iter__(self) -> Iterator[int]:
        return iter(self._indices)

    def __len__(self) -> int:
        return len(self._indices)
