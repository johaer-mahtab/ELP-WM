"""Zero-shot target benchmark loaders (iLIDS-VID, LS-VID, PRID-2011, CCVID, MEVID).

Pipeline role:
    Provides standardized TrackletRecord evaluation splits for zero-shot
    cross-dataset transfer from MARS without fine-tuning or camera SIEs.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import random
import re

from .tracklet_base import TrackletRecord

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
_INT_RE = re.compile(r"(\d+)")
_CAM_RE = re.compile(r"[cC](\d+)")
_MEVID_RE = re.compile(r"^(\d+)O(-?\d+)C(\d+)T(\d+)F(\d+)\.", re.IGNORECASE)


def _list_images(folder: Path) -> tuple[str, ...]:
    files = [
        p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTS
    ]
    files.sort(key=lambda p: p.name)
    return tuple(str(p) for p in files)


def _extract_int(text: str, default: int = 0) -> int:
    match = _INT_RE.search(text)
    return int(match.group(1)) if match else default


def _build_50_50_splits(
    cam1_map: dict[str, tuple[str, ...]],
    cam2_map: dict[str, tuple[str, ...]],
    num_splits: int,
    seed: int,
) -> list[tuple[list[TrackletRecord], list[TrackletRecord]]]:
    """Generate ``num_splits`` random 50/50 probe-vs-gallery splits."""
    common_ids = sorted(set(cam1_map.keys()) & set(cam2_map.keys()))
    if len(common_ids) < 2:
        raise ValueError(f"Expected >= 2 common identities, found {len(common_ids)}.")

    pid_lookup = {name: _extract_int(name, idx) for idx, name in enumerate(common_ids)}
    rng = random.Random(seed)
    splits: list[tuple[list[TrackletRecord], list[TrackletRecord]]] = []

    for _ in range(num_splits):
        shuffled = list(common_ids)
        rng.shuffle(shuffled)
        test_ids = sorted(shuffled[: len(shuffled) // 2])
        query: list[TrackletRecord] = []
        gallery: list[TrackletRecord] = []
        for idx, pid_name in enumerate(test_ids):
            pid = pid_lookup[pid_name]
            query.append(
                TrackletRecord(
                    img_paths=cam1_map[pid_name], pid=pid, camid=0, tracklet_id=idx * 2
                )
            )
            gallery.append(
                TrackletRecord(
                    img_paths=cam2_map[pid_name],
                    pid=pid,
                    camid=1,
                    tracklet_id=idx * 2 + 1,
                )
            )
        splits.append((query, gallery))
    return splits


def _find_subdir_pair(root: Path, candidates: tuple[tuple[str, ...], ...], cam_a: str, cam_b: str) -> tuple[Path, Path]:
    for parts in candidates:
        base = root.joinpath(*parts) if parts else root
        dir_a, dir_b = base / cam_a, base / cam_b
        if dir_a.is_dir() and dir_b.is_dir():
            return dir_a, dir_b
    raise FileNotFoundError(f"Could not locate {cam_a}/{cam_b} under {root}.")


def _load_ilids_cam_maps(root: str) -> tuple[dict[str, tuple[str, ...]], dict[str, tuple[str, ...]]]:
    cam1_dir, cam2_dir = _find_subdir_pair(
        Path(root), ((), ("sequences",), ("i-LIDS-VID", "sequences"), ("i-LIDS-VID",)), "cam1", "cam2"
    )
    cam1_map = {d.name: imgs for d in sorted(cam1_dir.iterdir()) if d.is_dir() and (imgs := _list_images(d))}
    cam2_map = {d.name: imgs for d in sorted(cam2_dir.iterdir()) if d.is_dir() and (imgs := _list_images(d))}
    return cam1_map, cam2_map


def load_ilids_vid(
    root: str, num_splits: int = 10, seed: int = 42
) -> list[tuple[list[TrackletRecord], list[TrackletRecord]]]:
    """Load iLIDS-VID as ``num_splits`` 50/50 Cam-1 query vs. Cam-2 gallery splits."""
    cam1_map, cam2_map = _load_ilids_cam_maps(root)
    return _build_50_50_splits(cam1_map, cam2_map, num_splits=num_splits, seed=seed)


def load_ilids_vid_train_split(
    root: str, split_idx: int = 0, num_splits: int = 10, seed: int = 42
) -> dict[str, object]:
    """Load disjoint 50/50 train, query, and gallery splits for iLIDS-VID."""
    if not (0 <= split_idx < num_splits):
        raise ValueError(f"split_idx={split_idx} must be in [0, {num_splits}).")
    cam1_map, cam2_map = _load_ilids_cam_maps(root)
    splits = _build_50_50_splits(cam1_map, cam2_map, num_splits=num_splits, seed=seed)
    query, gallery = splits[split_idx]
    common_ids = sorted(set(cam1_map.keys()) & set(cam2_map.keys()))
    rng = random.Random(seed)
    train_ids: list[str] = []
    for i in range(split_idx + 1):
        shuffled = list(common_ids)
        rng.shuffle(shuffled)
        if i == split_idx:
            train_ids = sorted(shuffled[len(shuffled) // 2 :])
    train_records: list[TrackletRecord] = []
    for relabeled_pid, pid_name in enumerate(train_ids):
        train_records.append(TrackletRecord(img_paths=cam1_map[pid_name], pid=relabeled_pid, camid=0, tracklet_id=len(train_records)))
        train_records.append(TrackletRecord(img_paths=cam2_map[pid_name], pid=relabeled_pid, camid=1, tracklet_id=len(train_records)))
    return {"train": train_records, "query": query, "gallery": gallery, "num_train_pids": len(train_ids)}


def load_prid2011(
    root: str,
    num_splits: int = 10,
    seed: int = 42,
    multi_shot_min_frames: int = 21,
) -> list[tuple[list[TrackletRecord], list[TrackletRecord]]]:
    """Load PRID-2011 multi-shot sequences as ``num_splits`` Cam-A vs. Cam-B splits."""
    cam_a_dir, cam_b_dir = _find_subdir_pair(
        Path(root),
        ((), ("multi_shot",), ("PRID-2011", "multi_shot"), ("prid_2011", "multi_shot")),
        "cam_a",
        "cam_b",
    )
    cam_a_map = {
        d.name: imgs
        for d in sorted(cam_a_dir.iterdir())
        if d.is_dir() and len(imgs := _list_images(d)) >= multi_shot_min_frames
    }
    cam_b_map = {
        d.name: imgs
        for d in sorted(cam_b_dir.iterdir())
        if d.is_dir() and len(imgs := _list_images(d)) >= multi_shot_min_frames
    }
    return _build_50_50_splits(cam_a_map, cam_b_map, num_splits=num_splits, seed=seed)


def _parse_list_file(
    root: Path, list_file: Path, default_outfit: int = -1
) -> list[TrackletRecord]:
    """Parse sequence list files formatted as ``<rel_path> <pid> <camid> [outfit]``."""
    records: list[TrackletRecord] = []
    with list_file.open("r", encoding="utf-8") as handle:
        for tid, line in enumerate(handle):
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            seq_rel, pid_s, cam_s = parts[0], parts[1], parts[2]
            outfit_id = int(parts[3]) if len(parts) >= 4 else default_outfit
            seq_dir = root / seq_rel
            if not seq_dir.is_dir():
                seq_dir = root / "sequence" / seq_rel
            if not seq_dir.is_dir():
                continue
            imgs = _list_images(seq_dir)
            if not imgs:
                continue
            records.append(
                TrackletRecord(
                    img_paths=imgs,
                    pid=int(pid_s),
                    camid=int(cam_s),
                    tracklet_id=tid,
                    outfit_id=outfit_id,
                )
            )
    return records


def _split_cross_camera_queries(records: list[TrackletRecord]) -> dict[str, list[TrackletRecord]]:
    """Select one query tracklet per identity while keeping all tracklets in gallery."""
    seen: set[int] = set()
    queries: list[TrackletRecord] = []
    for rec in records:
        if rec.pid not in seen:
            seen.add(rec.pid)
            queries.append(rec)
    return {"query": queries, "gallery": records}


def load_lsvid(root: str) -> dict[str, list[TrackletRecord]]:
    """Load LS-VID test query/gallery tracklets via ``list_sequence/`` or fallback scan."""
    root_path = Path(root)
    list_dir = root_path / "list_sequence"
    q_file = list_dir / "query.txt"
    g_file = list_dir / "gallery.txt"
    if q_file.is_file() and g_file.is_file():
        return {
            "query": _parse_list_file(root_path, q_file),
            "gallery": _parse_list_file(root_path, g_file),
        }

    for candidate in (list_dir / "list_seq_test.txt", root_path / "test.txt"):
        if candidate.is_file():
            records = _parse_list_file(root_path, candidate)
            return _split_cross_camera_queries(records)

    search_root = root_path / "sequence" if (root_path / "sequence").is_dir() else root_path
    records: list[TrackletRecord] = []
    for tid, folder in enumerate(sorted(p for p in search_root.rglob("*") if p.is_dir())):
        imgs = _list_images(folder)
        if not imgs:
            continue
        pid = _extract_int(folder.parent.name if folder.parent != search_root else folder.name, tid)
        cam_match = _CAM_RE.search(folder.name)
        camid = int(cam_match.group(1)) if cam_match else 0
        records.append(TrackletRecord(img_paths=imgs, pid=pid, camid=camid, tracklet_id=tid))
    return _split_cross_camera_queries(records)


def load_ccvid(root: str) -> dict[str, list[TrackletRecord]]:
    """Load CCVID test query/gallery tracklets preserving ``outfit_id``."""
    root_path = Path(root)
    for base in (root_path, root_path / "info"):
        q_file, g_file = base / "query.txt", base / "gallery.txt"
        if q_file.is_file() and g_file.is_file():
            return {
                "query": _parse_list_file(root_path, q_file, default_outfit=0),
                "gallery": _parse_list_file(root_path, g_file, default_outfit=0),
            }
        test_file = base / "test.txt"
        if test_file.is_file():
            return _split_cross_camera_queries(
                _parse_list_file(root_path, test_file, default_outfit=0)
            )

    records: list[TrackletRecord] = []
    for tid, folder in enumerate(sorted(p for p in root_path.rglob("*") if p.is_dir())):
        imgs = _list_images(folder)
        if not imgs:
            continue
        nums = _INT_RE.findall(folder.name)
        pid = _extract_int(folder.parent.name, int(nums[0]) if nums else tid)
        camid = int(nums[1]) if len(nums) >= 2 else 0
        outfit_id = int(nums[2]) if len(nums) >= 3 else 0
        records.append(
            TrackletRecord(
                img_paths=imgs, pid=pid, camid=camid, tracklet_id=tid, outfit_id=outfit_id
            )
        )
    return _split_cross_camera_queries(records)


def load_mevid(root: str) -> dict[str, list[TrackletRecord]]:
    """Load MEVID test query/gallery tracklets preserving ``outfit_id``."""
    root_path = Path(root)
    for base in (root_path, root_path / "info"):
        q_file, g_file = base / "query.txt", base / "gallery.txt"
        if q_file.is_file() and g_file.is_file():
            return {
                "query": _parse_list_file(root_path, q_file, default_outfit=0),
                "gallery": _parse_list_file(root_path, g_file, default_outfit=0),
            }

    scan_dir = root_path / "bbox_test" if (root_path / "bbox_test").is_dir() else root_path
    grouped: dict[tuple[int, int, int, int], list[tuple[int, str]]] = defaultdict(list)
    for path in sorted(scan_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in _IMAGE_EXTS:
            continue
        match = _MEVID_RE.match(path.name)
        if match is not None:
            pid, outfit_id, camid, t_id, f_id = (int(g) for g in match.groups())
            grouped[(pid, outfit_id, camid, t_id)].append((f_id, str(path)))

    records: list[TrackletRecord] = []
    for tid, key in enumerate(sorted(grouped.keys())):
        pid, outfit_id, camid, _ = key
        imgs = tuple(p for _, p in sorted(grouped[key]))
        records.append(
            TrackletRecord(
                img_paths=imgs, pid=pid, camid=camid, tracklet_id=tid, outfit_id=outfit_id
            )
        )
    return _split_cross_camera_queries(records)
