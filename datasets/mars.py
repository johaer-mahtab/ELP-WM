"""MARS video person Re-ID dataset loader and Colab Drive staging utility.

Pipeline role:
    Parses the MARS source dataset (625 train IDs; 636 test IDs with 0000
    distractors and 00-1 junk tracklets) from official .mat annotations or a
    bbox_train/bbox_test filename scan fallback, returning TrackletRecord splits.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import re
import shutil
from typing import Any
import zipfile

from scipy.io import loadmat

from .tracklet_base import TrackletRecord

_MARS_NAME_RE = re.compile(
    r"^([0-9-]+)C(\d+)T(\d+)F(\d+)\.(?:jpg|jpeg|png)$",
    re.IGNORECASE,
)
_IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def _parse_pid(pid_str: str) -> int:
    if pid_str == "00-1":
        return -1
    return int(pid_str)


def _resolve_mars_image_paths(bbox_dir: Path, names_file: Path | None) -> list[Path]:
    """Resolve ordered image paths matching MARS train_name.txt / test_name.txt."""
    if names_file is not None and names_file.is_file():
        paths: list[Path] = []
        with names_file.open("r", encoding="utf-8") as handle:
            for line in handle:
                name = line.strip()
                if not name:
                    continue
                direct = bbox_dir / name
                if direct.is_file():
                    paths.append(direct)
                else:
                    subdir = name[:4]
                    paths.append(bbox_dir / subdir / name)
        return paths

    all_imgs = [
        p
        for p in bbox_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in _IMAGE_EXTS
    ]
    all_imgs.sort(key=lambda p: p.name)
    return all_imgs


def _load_split_from_mat(
    bbox_dir: Path,
    mat_path: Path,
    mat_key: str,
    names_file: Path | None,
    relabel_train: bool,
) -> tuple[list[TrackletRecord], int]:
    """Build TrackletRecords from official MARS tracks_*_info.mat."""
    mat_data = loadmat(str(mat_path))
    if mat_key not in mat_data:
        fallback_keys = [k for k in mat_data.keys() if not k.startswith("__")]
        if not fallback_keys:
            raise KeyError(f"No data matrix found in {mat_path}")
        mat_key = fallback_keys[0]
    info = mat_data[mat_key]
    img_paths = _resolve_mars_image_paths(bbox_dir, names_file)

    raw_tracks: list[tuple[tuple[str, ...], int, int]] = []
    for row in info:
        start_idx, end_idx, pid, camid = (int(row[0]), int(row[1]), int(row[2]), int(row[3]))
        if relabel_train and pid <= 0:
            continue
        clip_paths = tuple(str(p) for p in img_paths[start_idx - 1 : end_idx])
        if not clip_paths:
            continue
        raw_tracks.append((clip_paths, pid, camid))

    if relabel_train:
        unique_pids = sorted({pid for _, pid, _ in raw_tracks})
        pid_map = {pid: idx for idx, pid in enumerate(unique_pids)}
        records = [
            TrackletRecord(
                img_paths=paths,
                pid=pid_map[pid],
                camid=camid,
                tracklet_id=tid,
            )
            for tid, (paths, pid, camid) in enumerate(raw_tracks)
        ]
        return records, len(unique_pids)

    records = [
        TrackletRecord(
            img_paths=paths,
            pid=pid,
            camid=camid,
            tracklet_id=tid,
            is_distractor=(pid == 0),
            is_junk=(pid < 0),
        )
        for tid, (paths, pid, camid) in enumerate(raw_tracks)
    ]
    return records, 0


def _scan_mars_directory(
    bbox_dir: Path,
    relabel_train: bool,
) -> tuple[list[TrackletRecord], int]:
    """Directory-scan fallback parsing PPPP C TTTT FFFF.jpg filenames."""
    grouped: dict[tuple[int, int, int], list[tuple[int, str]]] = defaultdict(list)
    for path in sorted(bbox_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in _IMAGE_EXTS:
            continue
        match = _MARS_NAME_RE.match(path.name)
        if match is None:
            continue
        pid = _parse_pid(match.group(1))
        camid = int(match.group(2))
        track_num = int(match.group(3))
        frame_num = int(match.group(4))
        if relabel_train and pid <= 0:
            continue
        grouped[(pid, camid, track_num)].append((frame_num, str(path)))

    sorted_keys = sorted(grouped.keys())
    pid_map: dict[int, int] = {}
    if relabel_train:
        unique_pids = sorted({k[0] for k in sorted_keys})
        pid_map = {pid: idx for idx, pid in enumerate(unique_pids)}

    records: list[TrackletRecord] = []
    for tid, key in enumerate(sorted_keys):
        pid, camid, _ = key
        frames = sorted(grouped[key], key=lambda item: (item[0], item[1]))
        img_paths = tuple(p for _, p in frames)
        out_pid = pid_map[pid] if relabel_train else pid
        records.append(
            TrackletRecord(
                img_paths=img_paths,
                pid=out_pid,
                camid=camid,
                tracklet_id=tid,
                is_distractor=(not relabel_train and pid == 0),
                is_junk=(not relabel_train and pid < 0),
            )
        )

    num_pids = len(pid_map) if relabel_train else 0
    return records, num_pids


def _select_fallback_queries(gallery: list[TrackletRecord]) -> list[TrackletRecord]:
    """Pick one valid query tracklet per non-distractor, non-junk identity."""
    seen_pids: set[int] = set()
    queries: list[TrackletRecord] = []
    for rec in gallery:
        if rec.is_distractor or rec.is_junk or rec.pid <= 0:
            continue
        if rec.pid not in seen_pids:
            seen_pids.add(rec.pid)
            queries.append(rec)
    return queries


def load_mars_dataset(root: str) -> dict[str, Any]:
    """Load MARS train, query, and gallery splits from ``root``.

    Inputs:
        root: Path to MARS root containing ``bbox_train/``, ``bbox_test/``, and
            optionally ``info/`` with ``tracks_train_info.mat``,
            ``tracks_test_info.mat``, and ``query_IDX.mat``.

    Outputs:
        Dict with keys ``"train"`` (list[TrackletRecord], pids relabeled
        0..num_train_pids-1), ``"query"`` (list[TrackletRecord]), ``"gallery"``
        (list[TrackletRecord] preserving distractors and junk), and
        ``"num_train_pids"`` (int).
    """
    root_path = Path(root)
    bbox_train = root_path / "bbox_train"
    bbox_test = root_path / "bbox_test"
    info_dir = root_path / "info"

    train_mat = info_dir / "tracks_train_info.mat"
    test_mat = info_dir / "tracks_test_info.mat"
    query_mat = info_dir / "query_IDX.mat"

    if bbox_train.is_dir():
        if train_mat.is_file():
            train_records, num_train_pids = _load_split_from_mat(
                bbox_train,
                train_mat,
                "track_train_info",
                info_dir / "train_name.txt",
                relabel_train=True,
            )
        else:
            train_records, num_train_pids = _scan_mars_directory(
                bbox_train, relabel_train=True
            )
    else:
        train_records, num_train_pids = [], 0

    if bbox_test.is_dir():
        if test_mat.is_file():
            gallery_records, _ = _load_split_from_mat(
                bbox_test,
                test_mat,
                "track_test_info",
                info_dir / "test_name.txt",
                relabel_train=False,
            )
        else:
            gallery_records, _ = _scan_mars_directory(bbox_test, relabel_train=False)

        if query_mat.is_file():
            q_data = loadmat(str(query_mat))
            q_key = "query_IDX" if "query_IDX" in q_data else next(
                k for k in q_data.keys() if not k.startswith("__")
            )
            q_indices = [int(x) - 1 for x in q_data[q_key].reshape(-1)]
            query_records = [
                gallery_records[i]
                for i in q_indices
                if 0 <= i < len(gallery_records)
                and not gallery_records[i].is_junk
                and not gallery_records[i].is_distractor
            ]
        else:
            query_records = _select_fallback_queries(gallery_records)
    else:
        query_records, gallery_records = [], []

    return {
        "train": train_records,
        "query": query_records,
        "gallery": gallery_records,
        "num_train_pids": num_train_pids,
    }


def stage_mars_zips(drive_dir: str, local_dir: str) -> None:
    """Copy MARS archives from Google Drive to local SSD and unpack them.

    Inputs:
        drive_dir: Source directory holding ``bbox_train.zip``, ``bbox_test.zip``,
            and optional ``info.zip`` or ``info/``.
        local_dir: Target local directory where archives are copied and extracted.
    """
    src_root = Path(drive_dir)
    dst_root = Path(local_dir)
    dst_root.mkdir(parents=True, exist_ok=True)

    for zip_name in ("bbox_train.zip", "bbox_test.zip", "info.zip"):
        src_zip = src_root / zip_name
        if not src_zip.is_file():
            continue
        dst_zip = dst_root / zip_name
        if not dst_zip.is_file() or dst_zip.stat().st_size != src_zip.stat().st_size:
            shutil.copy2(src_zip, dst_zip)
        target_dir = dst_root / zip_name[:-4]
        if not target_dir.is_dir():
            with zipfile.ZipFile(dst_zip, "r") as zf:
                zf.extractall(dst_root)

    src_info = src_root / "info"
    dst_info = dst_root / "info"
    if src_info.is_dir() and not dst_info.is_dir():
        shutil.copytree(src_info, dst_info)
