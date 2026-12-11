"""Behavioral regression tests for Wave 1 iLIDS-VID fixes."""

from __future__ import annotations

import json
from pathlib import Path
import pickle
import random
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch
import torch.nn.functional as F

from src.datasets import TrackletRecord, sample_clip_masks
from src.engine.config import get_ablation_preset
from src.engine.ema import ModelEMA
from src.engine.reliability_diag import PART_ZONES, diagnose_split_reliability
from src.engine.trainer import ELPWMTrainer
from src.models import ELPWMModel, build_model
from src.train import _WorkerSeedInit


def test_strided_per_part_block_chunk_weighting() -> None:
    torch.manual_seed(3)
    model = ELPWMModel(
        variant="A4_full", num_classes=4, stride=16, anchor_layer=1,
        embed_dim=32, depth=2, num_heads=4, pred_dim=16, pred_depth=2,
        pred_heads=2, part_dim=16, img_size=(64, 32), pool_mode="attn",
        salience_mode="per_slot_mlp", r_min=0.05, per_part_heads=True,
    )
    model.eval()

    c0_blocks = [F.one_hot(torch.tensor(0), 32).float()]
    c1_blocks = [F.one_hot(torch.tensor(1), 32).float()]
    for s in range(4):
        c0_blocks.append(F.one_hot(torch.tensor(2 * s), 16).float())
        c1_blocks.append(F.one_hot(torch.tensor(2 * s + 1), 16).float())
    f_chunk0 = torch.cat(c0_blocks, dim=0).unsqueeze(0)
    f_chunk1 = torch.cat(c1_blocks, dim=0).unsqueeze(0)
    r_chunk0 = torch.tensor([[1.0, 1.0, 1.0, 0.05]], dtype=torch.float32)
    r_chunk1 = torch.tensor([[0.05, 1.0, 1.0, 1.0]], dtype=torch.float32)

    calls = {"n": 0}

    def fake_forward_clip_eval(chunk: torch.Tensor) -> dict[str, torch.Tensor]:
        idx = calls["n"]
        calls["n"] += 1
        bsz, t_len = chunk.shape[:2]
        assert t_len == 8
        f_out = f_chunk0 if idx == 0 else f_chunk1
        r_out = r_chunk0 if idx == 0 else r_chunk1
        return {
            "f_hat_id": f_out.expand(bsz, -1).clone(),
            "r_s": r_out.expand(bsz, -1).clone(),
            "e_tm": torch.zeros((bsz, t_len, 5), dtype=torch.float32),
        }

    model.forward_clip_eval = fake_forward_clip_eval  # type: ignore[method-assign]
    x = torch.randn(16, 3, 64, 32)
    out = model.extract_tracklet(x, t_chunk=8, eval_mode="strided", flip_tta=False)
    assert calls["n"] == 2

    part1 = out["f_hat_id"][32 : 32 + 16]
    part4 = out["f_hat_id"][32 + 3 * 16 : 32 + 4 * 16]
    assert F.cosine_similarity(part1, c0_blocks[1], dim=0).item() > 0.95
    assert F.cosine_similarity(part4, c1_blocks[4], dim=0).item() > 0.95
    assert torch.allclose(out["r_s"], torch.tensor([0.525, 1.0, 1.0, 0.525]), atol=1e-6)


def _write_synthetic_tracklet(root: Path, name: str, pid: int, camid: int, val: int) -> TrackletRecord:
    tdir = root / name
    tdir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    for i in range(4):
        p = tdir / f"{i:02d}.jpg"
        arr = np.full((64, 32, 3), (val + i * 7) % 255, dtype=np.uint8)
        Image.fromarray(arr).save(p)
        paths.append(str(p))
    return TrackletRecord(
        img_paths=tuple(paths), pid=pid, camid=camid,
        tracklet_id=abs(hash(name)) % 10000, is_distractor=(pid == 0),
    )


def test_diagnose_split_reliability_output_and_rmin_sweep(tmp_path: Path) -> None:
    torch.manual_seed(7)
    model = ELPWMModel(
        variant="A4_full", num_classes=4, stride=16, anchor_layer=1,
        embed_dim=32, depth=2, num_heads=4, pred_dim=16, pred_depth=2,
        pred_heads=2, part_dim=16, img_size=(256, 128), pool_mode="attn",
        salience_mode="per_slot_mlp", r_min=0.05, per_part_heads=True,
    )
    q_recs = [_write_synthetic_tracklet(tmp_path, f"q_{p}", p, 0, p * 40) for p in (1, 2, 3)]
    g_recs = [
        _write_synthetic_tracklet(tmp_path, f"g_{p}", p, 1, p * 40 + 5)
        for p in (1, 2, 3, 0)
    ]
    diag = diagnose_split_reliability(
        model, q_recs, g_recs, torch.device("cpu"),
        t_chunk=4, eval_mode="strided", r_min_sweep=(0.05, 0.25, 0.5),
    )
    json.dumps(diag)

    for split_key in ("query", "gallery"):
        stats = diag["part_reliability_stats"][split_key]
        assert set(stats.keys()) == set(PART_ZONES)
        for zone_stats in stats.values():
            for metric_name in ("mean", "std", "min", "p10", "p50", "p90", "max"):
                assert np.isfinite(zone_stats[metric_name])
            assert 0.0 <= zone_stats["min"] <= zone_stats["p50"] <= zone_stats["max"] <= 1.0

    for key in (
        "weighted_metrics", "uniform_metrics", "global_only_metrics",
        "parts_only_weighted_metrics", "parts_only_uniform_metrics",
    ):
        m = diag[key]
        assert isinstance(m, dict)
        assert all(np.isfinite(m[k]) and 0.0 <= m[k] <= 1.0 for k in ("mAP", "rank1", "rank5"))

    assert set(diag["r_min_sweep"].keys()) == {"0.05", "0.25", "0.5"}
    for entry in diag["r_min_sweep"].values():
        assert all(np.isfinite(entry[k]) and 0.0 <= entry[k] <= 1.0 for k in ("mAP", "rank1", "rank5"))

    err = diag["error_summary"]
    assert isinstance(err["num_rank1_errors"], int)
    assert isinstance(err["errors_in_top5"], int) and isinstance(err["errors_in_top10"], int)
    assert len(err["worst_queries"]) == min(err["num_rank1_errors"], 10)


def test_model_ema_no_anchor_and_checkpoint_resume(tmp_path: Path) -> None:
    torch.manual_seed(11)
    cfg = get_ablation_preset("A4_full")
    cfg.output_dir = str(tmp_path / "ema_run")
    cfg.model.num_classes, cfg.model.ckpt_path = 4, None
    cfg.model.embed_dim, cfg.model.depth, cfg.model.num_heads, cfg.model.anchor_layer = 32, 2, 4, 1
    cfg.model.pred_dim, cfg.model.pred_depth, cfg.model.pred_heads, cfg.model.part_dim = 16, 2, 2, 16
    cfg.data.t, cfg.optim.epochs, cfg.optim.warmup_epochs = 4, 1, 1
    cfg.optim.checkpoint_interval, cfg.optim.eval_interval, cfg.optim.ema_decay = 1, 1, 0.9

    model = build_model(cfg)
    assert model.anchor is not None
    trainer = ELPWMTrainer(cfg=cfg, model=model, device=torch.device("cpu"))
    assert trainer.ema is not None and isinstance(trainer.ema, ModelEMA)
    assert trainer.ema.module.anchor is None
    assert all(not p.requires_grad for p in trainer.ema.module.parameters())

    masks = [sample_clip_masks(seq_len=4) for _ in range(4)]
    batch = {
        "x_clean": torch.randn(4, 4, 3, 256, 128),
        "x_aug": torch.randn(4, 4, 3, 256, 128),
        "context_mask": torch.stack([m["context_mask"] for m in masks]),
        "target_mask": torch.stack([m["target_mask"] for m in masks]),
        "m_valid": torch.stack([m["target_mask"] for m in masks]),
        "patch_valid": torch.ones((4, 4, 21 * 10), dtype=torch.bool),
        "pids": torch.tensor([0, 0, 1, 1], dtype=torch.long),
    }

    init_bn_mean = trainer.ema.module.head.bnneck.running_mean.clone()
    seen_eval_models: list[torch.nn.Module] = []

    def val_fn(eval_model: torch.nn.Module, _epoch: int) -> float:
        seen_eval_models.append(eval_model)
        return 0.75

    trainer.fit([batch], val_fn=val_fn)
    assert seen_eval_models == [trainer.ema.module]
    assert trainer.ema.num_updates == 1
    assert trainer.ema.module.head.bnneck.num_batches_tracked.item() == 1
    assert not torch.allclose(
        trainer.ema.module.head.bnneck.running_mean, init_bn_mean
    )

    best_ckpt = torch.load(Path(cfg.output_dir) / "best_checkpoint.pt", map_location="cpu", weights_only=False)
    last_ckpt = torch.load(Path(cfg.output_dir) / "last_checkpoint.pt", map_location="cpu", weights_only=False)
    ema_sd = trainer.ema.module.state_dict()
    online_sd = trainer.model.state_dict()
    assert any(not torch.allclose(ema_sd[k], online_sd[k]) for k in ema_sd if ema_sd[k].is_floating_point())
    for k, v in ema_sd.items():
        assert torch.allclose(best_ckpt["model"][k], v)
    assert "ema" in last_ckpt["extra"]

    cfg2 = get_ablation_preset("A4_full")
    cfg2.output_dir = str(tmp_path / "ema_resume")
    cfg2.model = cfg.model
    cfg2.data = cfg.data
    cfg2.optim = cfg.optim
    trainer2 = ELPWMTrainer(cfg=cfg2, model=build_model(cfg2), device=torch.device("cpu"))
    assert trainer2.ema is not None
    trainer2.fit([batch], resume_path=Path(cfg.output_dir) / "last_checkpoint.pt")
    assert trainer2.ema.num_updates == trainer.ema.num_updates
    assert trainer2.ema.decay == trainer.ema.decay
    for k, v in ema_sd.items():
        assert torch.allclose(trainer2.ema.module.state_dict()[k], v)


def test_worker_seed_init_distinct_streams_and_picklable(monkeypatch: pytest.MonkeyPatch) -> None:
    init_fn = pickle.loads(pickle.dumps(_WorkerSeedInit(42)))
    assert isinstance(init_fn, _WorkerSeedInit) and init_fn.base_seed == 42

    def _run_worker(worker_id: int) -> tuple[float, float, float, float, float]:
        ds = SimpleNamespace(
            rng=random.Random(42),
            transform=SimpleNamespace(rng=random.Random(42)),
        )
        monkeypatch.setattr(torch.utils.data, "get_worker_info", lambda: SimpleNamespace(dataset=ds))
        init_fn(worker_id)
        return (
            ds.rng.random(),
            ds.transform.rng.random(),
            random.random(),
            float(np.random.rand()),
            float(torch.rand(1).item()),
        )

    s0_a = _run_worker(0)
    s0_b = _run_worker(0)
    s1 = _run_worker(1)
    assert s0_a == s0_b
    for idx in range(len(s0_a)):
        assert s0_a[idx] != s1[idx]
