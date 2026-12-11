"""Unit tests for masking, transforms, PKTSampler, and dataset loaders.

Pipeline role:
    Validates ELP-WM data-pipeline invariants: 70% Frame-Split asymmetric
    routing vs. A2 mode, 30% Part-Stripe erased-patch/m_valid math, t=0 LOFO
    coverage, PKTSampler P/K guarantees, and MARS/target benchmark parsers.
"""

from __future__ import annotations

from pathlib import Path
import random

import numpy as np
from PIL import Image
from scipy.io import savemat
import torch
from torch.utils.data import DataLoader

from src.datasets import (
    EvalClipTransform, PKTSampler, SinglePassClipTransform, TrackletDataset,
    TrackletRecord, compute_erased_patch_masks, load_ccvid, load_ilids_vid,
    load_ilids_vid_train_split, load_lsvid, load_mars_dataset, load_mevid,
    load_prid2011, sample_clip_masks, sample_frame_indices,
)


def _save_img(path: Path, color: tuple[int, int, int] = (10, 20, 30)) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 64), color=color).save(path)
    return str(path)


def _make_pil_clip(num_frames: int = 4, size: tuple[int, int] = (128, 256)) -> list[Image.Image]:
    rng = np.random.default_rng(123)
    frames: list[Image.Image] = []
    for t in range(num_frames):
        arr = rng.integers(30, 225, size=(size[1], size[0], 3), dtype=np.uint8)
        arr[:20, :, 0] = (40 + t * 20) % 255
        frames.append(Image.fromarray(arr, mode="RGB"))
    return frames


def test_lofo_t0_coverage_and_mask_modes() -> None:
    rng = random.Random(42)
    lofo_t0_hits = 0
    for _ in range(80):
        out = sample_clip_masks(seq_len=4, mode_probs=(0.0, 1.0, 0.0), rng=rng)
        assert out["mode_id"] == 1 and out["mode_name"] == "lofo"
        assert 1 <= len(out["target_frames"]) <= 2
        assert not bool((out["context_mask"] & out["target_mask"]).any())
        if 0 in out["target_frames"]:
            lofo_t0_hits += 1
    assert lofo_t0_hits > 0

    for _ in range(30):
        p2f = sample_clip_masks(seq_len=4, mode_probs=(1.0, 0.0, 0.0), rng=rng)
        assert p2f["mode_id"] == 0 and max(p2f["context_frames"]) < min(p2f["target_frames"])
        assert bool(p2f["target_mask"][p2f["target_frames"]].all())

        ps = sample_clip_masks(seq_len=4, mode_probs=(0.0, 0.0, 1.0), rng=rng)
        assert ps["mode_id"] == 2 and len(ps["target_frames"]) >= 2
        assert not bool(ps["target_mask"][:, 0].any())
        assert 1 <= int(ps["target_mask"].any(dim=0).sum().item()) <= 2


def test_erased_patch_masks_stride12_and_stride16() -> None:
    v_none12, s_none12 = compute_erased_patch_masks(None, stride=12)
    assert v_none12.shape == (210,) and bool(v_none12.all())
    assert s_none12.shape == (4,) and not bool(s_none12.any())

    v_none16, s_none16 = compute_erased_patch_masks(None, stride=16)
    assert v_none16.shape == (128,) and bool(v_none16.all())
    assert s_none16.shape == (4,) and not bool(s_none16.any())

    v12, s12 = compute_erased_patch_masks((0, 0, 20, 20), stride=12)
    assert v12.shape == (210,) and bool(s12[0]) and not bool(s12[1:].any())
    assert not bool(v12[0])

    v16, s16 = compute_erased_patch_masks((208, 16, 24, 32), stride=16)
    assert v16.shape == (128,) and not bool(s16[:3].any()) and bool(s16[3])


def test_frame_split_asymmetric_clean_targets_vs_a2() -> None:
    clip = _make_pil_clip(num_frames=4)
    tf_asym = SinglePassClipTransform(
        stride=12, mode_probs=(0.5, 0.5, 0.0), asymmetric_color_jitter=True,
        p_jitter_fs=1.0, p_erase=1.0, seed=7,
    )
    out = tf_asym(clip)
    assert out["mode_id"] in (0, 1)
    assert out["x_clean"].shape == (4, 3, 256, 128) and out["x_aug"].shape == (4, 3, 256, 128)
    assert out["patch_valid"].shape == (4, 210)
    assert torch.equal(out["m_valid"], out["target_mask"])

    target_frames = [t for t in range(4) if bool(out["target_mask"][t].all())]
    context_frames = [t for t in range(4) if bool(out["context_mask"][t].all())]
    assert target_frames and context_frames
    for t in target_frames:
        assert torch.equal(out["x_aug"][t], out["x_clean"][t]) and bool(out["patch_valid"][t].all())
    for t in context_frames:
        assert not torch.equal(out["x_aug"][t], out["x_clean"][t]) and not bool(out["patch_valid"][t].all())

    tf_a2 = SinglePassClipTransform(
        stride=12, mode_probs=(1.0, 0.0, 0.0), asymmetric_color_jitter=False,
        p_jitter_fs=1.0, p_erase=1.0, seed=11,
    )
    out_a2 = tf_a2(clip)
    for t in range(4):
        if bool(out_a2["target_mask"][t, 0]):
            assert not bool(out_a2["m_valid"][t, 0]) and not bool(out_a2["patch_valid"][t].all())


def test_part_stripe_erased_m_valid_masking() -> None:
    clip = _make_pil_clip(num_frames=4)
    tf_ps = SinglePassClipTransform(
        stride=12, mode_probs=(0.0, 0.0, 1.0), p_jitter_ps=1.0, p_erase=1.0, seed=99
    )
    out = tf_ps(clip)
    assert out["mode_id"] == 2 and out["m_valid"].shape == (4, 5)
    assert bool((out["m_valid"] & ~out["target_mask"]).sum() == 0)
    slices = ((0, 5), (5, 10), (10, 16), (16, 21))
    for t in range(4):
        v_grid = out["patch_valid"][t].view(21, 10)
        for s, (r0, r1) in enumerate(slices):
            if bool((~v_grid[r0:r1, :]).any()):
                assert not bool(out["m_valid"][t, s + 1])


def test_pkt_sampler_and_dataset_integration(tmp_path: Path) -> None:
    records: list[TrackletRecord] = []
    for pid in range(10):
        for c in range(2 if pid < 5 else 6):
            paths = tuple(
                _save_img(tmp_path / f"p{pid}_c{c}_f{f}.jpg", (pid * 20, c * 30, f * 40))
                for f in range(3)
            )
            records.append(
                TrackletRecord(img_paths=paths, pid=pid, camid=(c % 3) + 1, tracklet_id=len(records))
            )

    dataset = TrackletDataset(records, seq_len=4, training=True, seed=42)
    sampler = PKTSampler(dataset, p_identities=4, k_clips=4, seed=42)
    assert len(sampler) == len(list(iter(sampler))) > 0 and len(sampler) % 16 == 0

    indices_ep0 = list(sampler)
    for start in range(0, len(indices_ep0), 16):
        batch_pids = [records[idx].pid for idx in indices_ep0[start : start + 16]]
        assert len(set(batch_pids)) == 4 and all(batch_pids.count(p) == 4 for p in set(batch_pids))

    sampler.set_epoch(1)
    assert list(sampler) != indices_ep0

    batch_dict = next(iter(DataLoader(dataset, batch_size=16, sampler=sampler)))
    assert batch_dict["x_clean"].shape == (16, 4, 3, 256, 128)
    assert batch_dict["x_aug"].shape == (16, 4, 3, 256, 128)
    assert batch_dict["m_valid"].shape == (16, 4, 5)
    assert batch_dict["patch_valid"].shape == (16, 4, 210)

    eval_ds = TrackletDataset(records[:2], seq_len=None, transform=EvalClipTransform(), training=False)
    assert eval_ds[0]["frames"].shape == (3, 3, 256, 128)
    assert sample_frame_indices(2, 4, training=True) == [0, 0, 1, 1]
    assert sample_frame_indices(10, 4, training=False) == [0, 3, 6, 9]


def test_mars_directory_and_mat_parser(tmp_path: Path) -> None:
    for split, items in (
        ("bbox_train", [("0005", "0005C1T0001F001.jpg"), ("0005", "0005C1T0001F002.jpg"),
                        ("0012", "0012C3T0002F001.jpg"), ("0000", "0000C2T0001F001.jpg")]),
        ("bbox_test", [("0101", "0101C1T0001F001.jpg"), ("0101", "0101C2T0002F001.jpg"),
                       ("0000", "0000C4T0001F001.jpg"), ("00-1", "00-1C1T0001F001.jpg")]),
    ):
        for subdir, fname in items:
            _save_img(tmp_path / split / subdir / fname)

    mars = load_mars_dataset(str(tmp_path))
    assert mars["num_train_pids"] == 2 and {r.pid for r in mars["train"]} == {0, 1}
    assert len(mars["gallery"]) == 4
    assert any(r.is_distractor and r.pid == 0 for r in mars["gallery"])
    assert any(r.is_junk and r.pid < 0 for r in mars["gallery"])
    assert len(mars["query"]) == 1 and mars["query"][0].pid == 101

    info_dir = tmp_path / "info"
    info_dir.mkdir(exist_ok=True)
    savemat(str(info_dir / "tracks_train_info.mat"), {"track_train_info": np.array([[2, 3, 5, 1], [4, 4, 12, 3]])})
    savemat(
        str(info_dir / "tracks_test_info.mat"),
        {"track_test_info": np.array([[1, 1, -1, 1], [2, 2, 0, 4], [3, 3, 101, 1], [4, 4, 101, 2]])},
    )
    savemat(str(info_dir / "query_IDX.mat"), {"query_IDX": np.array([[3]])})
    mars_mat = load_mars_dataset(str(tmp_path))
    assert mars_mat["num_train_pids"] == 2 and len(mars_mat["query"]) == 1 and mars_mat["query"][0].camid == 1
    assert sum(r.is_junk for r in mars_mat["gallery"]) == 1
    assert sum(r.is_distractor for r in mars_mat["gallery"]) == 1


def test_target_benchmark_loaders(tmp_path: Path) -> None:
    ilids = tmp_path / "ilids"
    for pid_idx in range(1, 5):
        for cam in ("cam1", "cam2"):
            _save_img(ilids / cam / f"person{pid_idx:03d}" / "001.png")
    ilids_splits = load_ilids_vid(str(ilids), num_splits=3, seed=42)
    assert len(ilids_splits) == 3 and len(ilids_splits[0][0]) == 2
    ilids_tr = load_ilids_vid_train_split(str(ilids), split_idx=0, num_splits=3, seed=42)
    assert ilids_tr["num_train_pids"] == 2 and len(ilids_tr["train"]) == 4
    assert {r.pid for r in ilids_tr["train"]} == {0, 1}
    tr_dirs = {Path(r.img_paths[0]).parent.name for r in ilids_tr["train"]}
    te_dirs = {Path(r.img_paths[0]).parent.name for r in ilids_tr["query"]}
    assert tr_dirs.isdisjoint(te_dirs) and ilids_tr["query"] == ilids_splits[0][0] and ilids_tr["gallery"] == ilids_splits[0][1]

    prid = tmp_path / "prid"
    for pid_idx, n_frames in ((1, 22), (2, 22), (3, 5)):
        for cam in ("cam_a", "cam_b"):
            for f in range(n_frames):
                _save_img(prid / "multi_shot" / cam / f"person_{pid_idx:04d}" / f"{f:03d}.png")
    prid_splits = load_prid2011(str(prid), num_splits=2, seed=42, multi_shot_min_frames=21)
    assert len(prid_splits) == 2 and len(prid_splits[0][0]) == 1

    lsvid = tmp_path / "lsvid"
    for seq in ("s1", "s2", "s3"):
        _save_img(lsvid / "sequence" / seq / "001.jpg")
    (lsvid / "list_sequence").mkdir(parents=True, exist_ok=True)
    (lsvid / "list_sequence" / "list_seq_test.txt").write_text("s1 1 1\ns2 1 2\ns3 2 1\n", encoding="utf-8")
    ls = load_lsvid(str(lsvid))
    assert len(ls["query"]) == 2 and len(ls["gallery"]) == 3

    ccvid = tmp_path / "ccvid"
    for split, seq, pid, cam, outfit in (("query", "q1", 1, 1, 2), ("gallery", "g1", 1, 2, 3)):
        _save_img(ccvid / seq / "001.jpg")
        (ccvid / f"{split}.txt").write_text(f"{seq} {pid} {cam} {outfit}\n", encoding="utf-8")
    cc = load_ccvid(str(ccvid))
    assert cc["query"][0].outfit_id == 2 and cc["gallery"][0].outfit_id == 3

    mevid = tmp_path / "mevid"
    _save_img(mevid / "bbox_test" / "0001O005C002T0001F0001.jpg")
    mv = load_mevid(str(mevid))
    assert mv["gallery"][0].outfit_id == 5 and mv["gallery"][0].camid == 2
