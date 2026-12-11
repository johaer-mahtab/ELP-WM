"""Integration, resume, anchor-audit, and PersistBench stress tests for ELP-WM.

Inputs:
    - Synthetic PIL/tensor clips, temporary tracklet files, and YAML configs.
Outputs:
    - Pytest assertions covering all 9 ablation variants, checkpoint save/resume
      equivalence, PersistBench blackout/stripe/distractor + ROC-AUC logic,
      blocks.8 anchor retention, and chunked/uniform split evaluation.
Pipeline role:
    Validates end-to-end wiring between `engine`, `models`, `datasets`,
    `losses`, and `retrieval` before GPU training runs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch

from src.datasets import TrackletRecord, sample_clip_masks
from src.engine.config import (
    VALID_VARIANTS,
    get_ablation_preset,
    load_config,
    save_config,
)
from src.engine.evaluator import compute_anchor_retention, evaluate_split
from src.engine.repro import _restore_rng_state, load_checkpoint, save_checkpoint, seed_everything
from src.engine.stress_tests import (
    apply_mid_blackout,
    apply_persistent_stripe_occlusion,
    compute_reliability_occlusion_correlation,
    compute_surprise_roc_auc,
    inject_distractor_frames,
    run_stress_suite,
)
from src.engine.trainer import ELPWMTrainer, train_one_step
from src.models import TruncatedFrozenAnchor, build_model


def _make_tiny_cfg(variant: str, tmp_path: Path):
    cfg = get_ablation_preset(variant)
    cfg.output_dir = str(tmp_path / variant.lower())
    cfg.model.num_classes = 4
    cfg.model.ckpt_path = None
    cfg.model.embed_dim = 64
    cfg.model.depth = 2
    cfg.model.num_heads = 4
    cfg.model.anchor_layer = 1
    cfg.model.pred_dim = 32
    cfg.model.pred_depth = 2
    cfg.model.pred_heads = 4
    cfg.model.part_dim = 16
    cfg.data.t = 4
    cfg.optim.epochs = 2
    cfg.optim.warmup_epochs = 1
    cfg.optim.checkpoint_interval = 1
    cfg.optim.eval_interval = 1
    return cfg


def _make_batch(bsz: int = 4, t_len: int = 4, stride: int = 12, seed: int = 7):
    gen = torch.Generator().manual_seed(seed)
    x_clean = torch.randn(bsz, t_len, 3, 256, 128, generator=gen)
    x_aug = x_clean.clone()
    h_p = (256 - 16) // stride + 1
    w_p = (128 - 16) // stride + 1
    c_masks, t_masks = [], []
    for _ in range(bsz):
        info = sample_clip_masks(seq_len=t_len)
        c_masks.append(info["context_mask"])
        t_masks.append(info["target_mask"])
    context_mask = torch.stack(c_masks, dim=0)
    target_mask = torch.stack(t_masks, dim=0)
    return {
        "x_clean": x_clean,
        "x_aug": x_aug,
        "context_mask": context_mask,
        "target_mask": target_mask,
        "m_valid": target_mask.clone(),
        "patch_valid": torch.ones((bsz, t_len, h_p * w_p), dtype=torch.bool),
        "pids": torch.tensor([0, 0, 1, 1], dtype=torch.long),
    }


def test_yaml_configs_and_overrides(tmp_path: Path) -> None:
    cfg_dir = Path("src/configs")
    yamls = sorted(cfg_dir.glob("*.yaml"))
    assert len(yamls) == 11
    for yml in yamls:
        cfg = load_config(yml, overrides={"seed": 99, "optim.epochs": 3})
        assert cfg.seed == 99
        assert cfg.optim.epochs == 3
        saved = save_config(cfg, tmp_path / yml.name)
        reloaded = load_config(saved)
        assert reloaded.model.variant == cfg.model.variant
        assert reloaded.model.stride == cfg.model.stride


@pytest.mark.parametrize("variant", VALID_VARIANTS)
def test_all_nine_variants_train_one_step(variant: str, tmp_path: Path) -> None:
    seed_everything(42)
    cfg = _make_tiny_cfg(variant, tmp_path)
    model = build_model(cfg)
    trainer = ELPWMTrainer(cfg=cfg, model=model, device=torch.device("cpu"))
    batch = _make_batch(bsz=4, t_len=cfg.data.t, stride=cfg.model.stride)

    metrics = train_one_step(
        model=trainer.model,
        anchor=trainer.anchor,
        criterion=trainer.criterion,
        optimizer=trainer.optimizer,
        batch=batch,
        epoch=6,
        device=trainer.device,
        amp_dtype=trainer.amp_dtype,
        grad_clip=cfg.optim.grad_clip,
        use_wm_loss=trainer.use_wm_loss,
        use_anchor_loss=trainer.use_anchor_loss,
        gamma_warmup_epochs=cfg.loss.voe_gamma_warmup_epochs,
    )
    assert np.isfinite(metrics["total"])
    if variant in ("A2", "A3", "A4_attn", "A4_full", "S1"):
        assert metrics["wm"] > 0.0
    if trainer.anchor is not None:
        assert all(p.grad is None for p in trainer.anchor.parameters())


def test_checkpoint_save_and_resume_equivalence(tmp_path: Path) -> None:
    seed_everything(123)
    cfg = _make_tiny_cfg("A4_full", tmp_path)
    model_a = build_model(cfg)
    trainer_a = ELPWMTrainer(cfg=cfg, model=model_a, device=torch.device("cpu"))
    batch1 = _make_batch(bsz=4, t_len=4, stride=12, seed=1)
    batch2 = _make_batch(bsz=4, t_len=4, stride=12, seed=2)

    train_one_step(
        trainer_a.model, trainer_a.anchor, trainer_a.criterion,
        trainer_a.optimizer, batch1, epoch=2, device=trainer_a.device,
        use_wm_loss=trainer_a.use_wm_loss, use_anchor_loss=trainer_a.use_anchor_loss,
    )
    trainer_a.scheduler.step()
    ckpt_path = save_checkpoint(
        tmp_path / "resume.pt", trainer_a.model, trainer_a.optimizer,
        trainer_a.scheduler, trainer_a.scaler, epoch=1, best_metric=0.5, config=cfg,
    )

    m_cont = train_one_step(
        trainer_a.model, trainer_a.anchor, trainer_a.criterion,
        trainer_a.optimizer, batch2, epoch=3, device=trainer_a.device,
        use_wm_loss=trainer_a.use_wm_loss, use_anchor_loss=trainer_a.use_anchor_loss,
    )

    seed_everything(123)
    model_b = build_model(cfg)
    trainer_b = ELPWMTrainer(cfg=cfg, model=model_b, device=torch.device("cpu"))
    meta = load_checkpoint(
        ckpt_path, trainer_b.model, trainer_b.optimizer,
        trainer_b.scheduler, trainer_b.scaler, map_location="cpu", restore_rng=True,
    )
    orig_cpu_rng = torch.get_rng_state()
    _restore_rng_state({"torch_cpu": orig_cpu_rng.to(torch.int64)})
    assert torch.equal(torch.get_rng_state(), orig_cpu_rng)
    assert meta["epoch"] == 1
    m_resumed = train_one_step(
        trainer_b.model, trainer_b.anchor, trainer_b.criterion,
        trainer_b.optimizer, batch2, epoch=3, device=trainer_b.device,
        use_wm_loss=trainer_b.use_wm_loss, use_anchor_loss=trainer_b.use_anchor_loss,
    )
    assert m_cont["total"] == pytest.approx(m_resumed["total"], abs=1e-6)
    for pa, pb in zip(trainer_a.model.parameters(), trainer_b.model.parameters()):
        assert torch.allclose(pa, pb, atol=1e-6)

    fit_res = trainer_b.fit([batch1], val_fn=lambda _m, ep: float(ep) * 0.1)
    assert (Path(cfg.output_dir) / "last_checkpoint.pt").is_file()
    assert (Path(cfg.output_dir) / "best_checkpoint.pt").is_file()
    assert (Path(cfg.output_dir) / "metrics.jsonl").is_file()
    assert fit_res["best_metric"] == pytest.approx(0.2)


def test_persistbench_stress_primitives_and_suite(tmp_path: Path) -> None:
    clips = torch.ones((2, 8, 3, 256, 128))
    for ratio, expected_zero in ((0.25, 2), (0.50, 4), (0.75, 6)):
        blk, mask = apply_mid_blackout(clips, ratio=ratio)
        assert int(mask[0].sum().item()) == expected_zero
        assert torch.all(blk[mask] == 0.0)
        assert torch.all(blk[~mask] == 1.0)

    occ = apply_persistent_stripe_occlusion(clips, stripes=(4,), frame_ratio=0.5, stride=12)
    assert torch.all(occ[:, 2:6, :, 192:256, :] == 0.0)
    assert torch.all(occ[:, 2:6, :, 0:180, :] == 1.0)

    rel = torch.tensor([[0.9, 0.9, 0.9, 0.55], [0.85, 0.88, 0.91, 0.60]])
    occ_mask = torch.tensor([[False, False, False, True], [False, False, False, True]])
    corr = compute_reliability_occlusion_correlation(rel, occ_mask)
    assert corr["reliability_drop"] > 0.25
    assert corr["pearson_corr"] < -0.9

    dist_pool = torch.full((5, 3, 256, 128), 7.0)
    for k in (1, 2, 4):
        inj, d_mask = inject_distractor_frames(clips, dist_pool, k=k, rng=42)
        assert torch.all(d_mask.sum(dim=1) == k)
        assert torch.all(inj[d_mask] == 7.0)
        assert torch.all(inj[~d_mask] == 1.0)

    scores = torch.tensor([[0.1, 0.9, 0.2, 0.85]])
    labels = torch.tensor([[False, True, False, True]])
    assert compute_surprise_roc_auc(scores, labels) == pytest.approx(1.0)
    assert compute_surprise_roc_auc(-scores, labels) == pytest.approx(0.0)

    cfg = _make_tiny_cfg("A4_full", tmp_path)
    model = build_model(cfg)
    suite = run_stress_suite(
        model=model,
        q_frames=torch.randn(4, 6, 3, 256, 128),
        g_frames=torch.randn(4, 6, 3, 256, 128),
        q_pids=torch.tensor([1, 2, 3, 4]),
        q_camids=torch.tensor([0, 0, 0, 0]),
        g_pids=torch.tensor([1, 2, 3, 4]),
        g_camids=torch.tensor([1, 1, 1, 1]),
        distractor_frames=torch.randn(6, 3, 256, 128),
        device=torch.device("cpu"),
        stride=12,
    )
    assert "0.5" in suite["blackout"]
    assert "k=2" in suite["distractor"]
    assert "surprise_roc_auc" in suite["distractor"]["k=2"]


def test_anchor_retention_and_eval_split(tmp_path: Path) -> None:
    cfg = _make_tiny_cfg("A4_full", tmp_path)
    model = build_model(cfg)
    anchor = TruncatedFrozenAnchor(
        stride=12, embed_dim=64, anchor_layer=1, num_heads=4
    )
    anchor.copy_from_backbone(model.backbone)

    loader = [{"x_clean": torch.randn(2, 4, 3, 256, 128)}]
    ret_exact = compute_anchor_retention(model, anchor, loader, torch.device("cpu"))
    assert ret_exact["blocks8_cosine_sim"] == pytest.approx(1.0, abs=1e-4)

    with torch.no_grad():
        for p in model.backbone.blocks[0].parameters():
            p.add_(0.5)
    ret_drifted = compute_anchor_retention(model, anchor, loader, torch.device("cpu"))
    assert ret_drifted["blocks8_cosine_sim"] < 0.99

    q_recs, g_recs = [], []
    for idx, pid in enumerate((1, 2)):
        for cam, bucket in ((0, q_recs), (1, g_recs)):
            paths = []
            for f in range(5):
                p = tmp_path / f"img_{idx}_{cam}_{f}.png"
                Image.fromarray(np.full((32, 16, 3), 40 * (idx + 1), dtype=np.uint8)).save(p)
                paths.append(str(p))
            bucket.append(TrackletRecord(tuple(paths), pid=pid, camid=cam, tracklet_id=len(bucket)))

    res = evaluate_split(model, q_recs, g_recs, torch.device("cpu"), t_chunk=4, eval_mode="chunked")
    assert 0.0 <= res["mAP"] <= 1.0
    assert res["num_valid_queries"] == 2


def test_epoch_progress_five_epoch_val_and_100_default(tmp_path: Path, capsys) -> None:
    default_cfg = load_config("src/configs/a4_full.yaml")
    assert default_cfg.optim.epochs == 100 and default_cfg.optim.eval_interval == 5

    cfg = _make_tiny_cfg("A4_full", tmp_path)
    cfg.optim.epochs, cfg.optim.eval_interval, cfg.optim.checkpoint_interval = 6, 5, 5
    trainer = ELPWMTrainer(cfg=cfg, model=build_model(cfg), device=torch.device("cpu"))
    batch = _make_batch(bsz=4, t_len=4, stride=12, seed=9)

    class _SamplerLoader:
        def __init__(self, items):
            self._items, self.epochs, self.sampler = items, [], self

        def set_epoch(self, ep: int) -> None:
            self.epochs.append(ep)

        def __len__(self) -> int:
            return len(self._items)

        def __iter__(self):
            return iter(self._items)

    loader, val_epochs = _SamplerLoader([batch]), []

    def _val_fn(_m: torch.nn.Module, ep: int) -> dict[str, float]:
        val_epochs.append(ep)
        return {"mAP": 0.4 if ep == 5 else 0.3, "rank1": 0.6, "rank5": 0.8, "eval_time_sec": 0.1}

    summary = trainer.fit(loader, val_fn=_val_fn)
    out = capsys.readouterr().out
    assert loader.epochs == [1, 2, 3, 4, 5, 6]
    assert val_epochs == [5, 6] and summary["best_metric"] == pytest.approx(0.4)
    assert "[Epoch 001/006]" in out and "[Val Epoch 005/006] mAP=0.4000" in out
    assert (Path(cfg.output_dir) / "best_checkpoint.pt").is_file()
