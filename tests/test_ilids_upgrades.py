"""Targeted verification tests for iLIDS-VID model, data, loss, and engine upgrades."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch

from src.datasets import PKTSampler, SinglePassClipTransform, TrackletRecord, sample_clip_masks
from src.datasets.transforms import _sample_jitter_params
from src.engine.config import load_config, save_config
from src.engine.trainer import ELPWMTrainer, train_one_step
from src.losses import BatchHardTripletLoss, ELPWMCompositeLoss
from src.models import ELPWMModel, EntityPartTokenizer, SeparatedBNNeckHead, VoESurpriseAggregator, build_model
from src.train import _load_warm_start


def test_camera_balanced_pkt_sampler_and_repeats() -> None:
    records = [
        TrackletRecord(img_paths=("a.jpg",), pid=pid, camid=cam, tracklet_id=pid * 2 + cam)
        for pid in range(8)
        for cam in (0, 1)
    ]
    sampler_1 = PKTSampler(records, p_identities=4, k_clips=4, seed=42, camera_balanced=True, repeats=1)
    indices_1 = list(sampler_1)
    assert len(indices_1) == 8 * 4  # 8 PIDs * 1 chunk of K=4 each
    for start in range(0, len(indices_1), 16):
        batch = indices_1[start : start + 16]
        by_pid: dict[int, list[int]] = {}
        for idx in batch:
            rec = records[idx]
            by_pid.setdefault(rec.pid, []).append(rec.camid)
        assert len(by_pid) == 4
        for cams in by_pid.values():
            assert cams.count(0) == 2 and cams.count(1) == 2

    sampler_2 = PKTSampler(records, p_identities=4, k_clips=4, seed=42, camera_balanced=True, repeats=2)
    indices_2 = list(sampler_2)
    assert len(indices_2) == 2 * len(indices_1)


def test_zero_hue_jitter_and_soft_margin_triplet() -> None:
    assert _sample_jitter_params(random.Random(0), hue=0.0)[3] == 0.0
    red_frames = [Image.new("RGB", (16, 32), color=(255, 0, 0)) for _ in range(4)]

    tf_no_hue = SinglePassClipTransform(
        img_size=(32, 16), stride=16, p_flip=0.0, pad=0, p_jitter_fs=1.0, p_jitter_ps=1.0,
        p_erase=0.0, color_jitter_hue=0.0, seed=11,
    )
    for seed in range(6):
        out = tf_no_hue(red_frames, rng=random.Random(seed))
        # Without hue rotation, pure red (R, 0, 0) keeps G == B across brightness/contrast/saturation.
        assert torch.allclose(out["x_aug"][:, 1], out["x_aug"][:, 2], atol=1e-6)

    tf_hue = SinglePassClipTransform(
        img_size=(32, 16), stride=16, p_flip=0.0, pad=0, p_jitter_fs=1.0, p_jitter_ps=1.0,
        p_erase=0.0, color_jitter_hue=0.25, seed=11,
    )
    out_hue = tf_hue(red_frames, rng=random.Random(3))
    assert not torch.allclose(out_hue["x_aug"][:, 1], out_hue["x_aug"][:, 2], atol=1e-4)

    pids = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    base = torch.tensor([[0.0, 0.0], [0.1, 0.0], [2.0, 0.0], [2.1, 0.0]], dtype=torch.float32)

    emb_hinge = base.clone().requires_grad_(True)
    loss_hinge = BatchHardTripletLoss(margin=0.3, soft_margin=False)(emb_hinge, pids)
    assert loss_hinge.item() == 0.0

    emb_soft = base.clone().requires_grad_(True)
    loss_soft = BatchHardTripletLoss(margin=0.3, soft_margin=True)(emb_soft, pids)
    assert loss_soft.item() > 0.0
    loss_soft.backward()
    assert emb_soft.grad is not None and torch.isfinite(emb_soft.grad).all()
    assert emb_soft.grad.abs().max().item() > 0.0


def test_attention_tokenizer_zero_init_matches_mean_and_trains() -> None:
    torch.manual_seed(5)
    tok_mean = EntityPartTokenizer(embed_dim=32, stride=16, num_parts=4, pool_mode="mean")
    tok_attn = EntityPartTokenizer(embed_dim=32, stride=16, num_parts=4, pool_mode="attn")
    tok_attn.load_state_dict(tok_mean.state_dict(), strict=False)

    cls_tok = torch.randn(2, 3, 32, requires_grad=True)
    patch_grid = torch.randn(2, 3, 16, 8, 32, requires_grad=True)
    out_mean = tok_mean(cls_tok, patch_grid)
    out_attn = tok_attn(cls_tok, patch_grid)
    assert torch.allclose(out_attn, out_mean, atol=1e-6)

    loss = (out_attn * torch.randn_like(out_attn)).sum()
    loss.backward()
    assert patch_grid.grad is not None and torch.isfinite(patch_grid.grad).all()
    assert tok_attn.spatial_attn is not None
    for mod in tok_attn.spatial_attn:
        assert mod[1].weight.grad is not None and mod[1].weight.grad.abs().max().item() > 0.0


def test_voe_per_slot_mlp_low_r_min_and_autocast_grads() -> None:
    torch.manual_seed(9)
    voe = VoESurpriseAggregator(embed_dim=768, num_parts=4, r_min=0.05, salience_mode="per_slot_mlp")
    u = torch.randn(2, 4, 5, 768, requires_grad=True)
    u_hat = -u.detach()

    out = voe(u, u_hat_lofo=u_hat, voe_gamma_enabled=True)
    assert (out["r_s"] >= 0.05).all() and (out["r_s"] < 0.5).all()
    (out["m_s"].sum() + out["r_s"].sum()).backward()
    assert u.grad is not None and torch.isfinite(u.grad).all()
    assert voe.slot_salience is not None
    for mod in voe.slot_salience:
        assert mod[0].weight.grad is not None and torch.isfinite(mod[0].weight.grad).all()

    voe.zero_grad()
    u_bf16 = torch.randn(2, 4, 5, 768, dtype=torch.bfloat16, requires_grad=True)
    u_hat_bf16 = -u_bf16.detach()
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out_amp = voe(u_bf16, u_hat_lofo=u_hat_bf16, voe_gamma_enabled=True)
    assert out_amp["r_s"].dtype == torch.float32 and (out_amp["r_s"] < 0.5).all()
    (out_amp["m_s"].sum() + out_amp["r_s"].sum()).backward()
    assert u_bf16.grad is not None and torch.isfinite(u_bf16.grad).all()
    for p in voe.parameters():
        assert p.grad is not None and p.grad.dtype == torch.float32 and torch.isfinite(p.grad).all()


def test_per_part_heads_composite_loss_and_zero_predictor_leakage() -> None:
    torch.manual_seed(13)
    head = SeparatedBNNeckHead(embed_dim=768, part_dim=256, num_parts=4, num_classes=10, mode="part", per_part_heads=True)
    m_s = torch.randn(4, 5, 768, requires_grad=True)
    pids = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    out = head(m_s)
    assert out["f_hat_id"].shape == (4, 1792)
    assert len(out["part_logits"]) == 4 and len(out["part_f_id"]) == 4

    criterion = ELPWMCompositeLoss(embed_dim=768, soft_margin=True, part_loss_weight=1.0)
    losses = criterion(out, pids, use_wm_loss=False, use_anchor_loss=False)
    losses["id"].backward()
    assert head.global_classifier is not None and head.global_classifier.weight.grad is not None
    assert head.global_classifier.weight.grad.abs().max().item() > 0.0
    assert head.part_classifiers is not None and head.part_bnnecks is not None
    for cls, bn in zip(head.part_classifiers, head.part_bnnecks):
        assert cls.weight.grad is not None and cls.weight.grad.abs().max().item() > 0.0
        assert bn.weight.grad is not None and bn.weight.grad.abs().max().item() > 0.0

    model = ELPWMModel(
        variant="A4_full", num_classes=6, stride=16, anchor_layer=1, embed_dim=32, depth=2,
        num_heads=4, pred_dim=16, pred_depth=2, pred_heads=2, part_dim=16, img_size=(64, 32),
        pool_mode="attn", salience_mode="per_slot_mlp", r_min=0.05, per_part_heads=True,
    )
    x = torch.randn(4, 4, 3, 64, 32)
    ctx = torch.zeros(4, 4, 5, dtype=torch.bool)
    ctx[:, :2] = True
    m_out = model.forward_train(x, x_clean=x, context_mask=ctx, target_mask=~ctx)
    m_losses = ELPWMCompositeLoss(embed_dim=32, soft_margin=True)(m_out, pids, use_wm_loss=False, use_anchor_loss=False)
    m_losses["id"].backward()
    assert model.predictor is not None
    for p in model.predictor.parameters():
        assert p.grad is None or p.grad.abs().max().item() == 0.0
    assert model.head.global_classifier is not None and model.head.global_classifier.weight.grad.abs().max().item() > 0.0
    for cls, bn in zip(model.head.part_classifiers, model.head.part_bnnecks):
        assert cls.weight.grad.abs().max().item() > 0.0 and bn.weight.grad.abs().max().item() > 0.0


def test_strided_chunking_and_flip_tta_symmetry() -> None:
    torch.manual_seed(17)
    model = ELPWMModel(
        variant="A4_full", num_classes=6, stride=16, anchor_layer=1, embed_dim=32, depth=2,
        num_heads=4, pred_dim=16, pred_depth=2, pred_heads=2, part_dim=16, img_size=(64, 32),
        pool_mode="attn", salience_mode="per_slot_mlp", r_min=0.05, per_part_heads=True,
    )
    model.eval()
    chunk_lens: list[int] = []
    orig_fwd = model.forward_clip_eval

    def spy_fwd(chunk: torch.Tensor) -> dict[str, torch.Tensor]:
        chunk_lens.append(int(chunk.shape[1]))
        return orig_fwd(chunk)

    model.forward_clip_eval = spy_fwd  # type: ignore[method-assign]
    x17 = torch.randn(17, 3, 64, 32)
    with torch.no_grad():
        res_a = model.extract_tracklet(x17, t_chunk=8, eval_mode="strided", flip_tta=True)
        assert chunk_lens == [6, 6, 5, 6, 6, 5]
        res_b = model.extract_tracklet(torch.flip(x17, dims=(-1,)), t_chunk=8, eval_mode="strided", flip_tta=True)

    assert res_a["e_tm"].shape == (17, 5)
    assert torch.allclose(res_a["f_hat_id"], res_b["f_hat_id"], atol=1e-6)
    assert torch.allclose(res_a["r_s"], res_b["r_s"], atol=1e-6)
    assert torch.allclose(res_a["e_tm"], res_b["e_tm"], atol=1e-6)


def test_warm_start_syncs_frozen_anchor(tmp_path: Path) -> None:
    torch.manual_seed(21)
    kw = dict(variant="A4_full", stride=16, anchor_layer=1, embed_dim=32, depth=2, num_heads=4, pred_dim=16, pred_depth=2, pred_heads=2, part_dim=16, img_size=(64, 32))
    src = ELPWMModel(num_classes=8, **kw)
    with torch.no_grad():
        for p in src.backbone.parameters():
            p.add_(0.5)
    ckpt = tmp_path / "mars_warm.pt"
    torch.save({"model": src.state_dict()}, ckpt)

    dst = ELPWMModel(num_classes=4, **kw)
    assert dst.anchor is not None
    _load_warm_start(dst, str(ckpt))
    dst.anchor.copy_from_backbone(dst.backbone)

    x = torch.randn(2, 2, 3, 64, 32)
    with torch.no_grad():
        assert torch.allclose(dst.backbone(x)["z8"], dst.anchor(x), atol=1e-6)
    assert all(not p.requires_grad for p in dst.anchor.parameters())


def test_a4_full_ilids_yaml_roundtrip_and_train_step(tmp_path: Path) -> None:
    cfg = load_config("src/configs/a4_full_ilids.yaml")
    assert cfg.data.dataset == "ilids_vid" and cfg.data.camera_balanced and cfg.data.color_jitter_hue == 0.0
    assert cfg.data.p == 16 and cfg.data.k == 2 and cfg.data.repeats == 2
    assert cfg.model.pool_mode == "attn" and cfg.model.salience_mode == "per_slot_mlp"
    assert cfg.model.g_min == 0.25 and cfg.model.r_min == 0.05 and cfg.model.per_part_heads
    assert not cfg.model.local_branch and not cfg.model.local_patch_shift and cfg.model.surprise_mode == "cosine"
    assert cfg.model.use_visibility_head and cfg.model.temporal_refiner and cfg.model.use_xview_wm
    assert cfg.model.temporal_dim == 256 and cfg.model.temporal_heads == 4
    assert cfg.data.copypaste_prob == 0.5 and cfg.data.copypaste_persistent_prob == 0.5
    assert cfg.loss.lambda_anc == 0.1 and cfg.loss.soft_margin is False
    assert cfg.loss.metric_loss == "triplet" and cfg.loss.visibility_gated_part_loss
    assert cfg.loss.lambda_vis == 0.1 and cfg.loss.lambda_xview == 0.15
    assert cfg.optim.weight_decay == 0.02 and cfg.optim.ema_decay == 0.99 and cfg.optim.layer_decay == 1.0
    assert cfg.eval.eval_mode == "tracklet_global" and cfg.eval.flip_tta

    reloaded = load_config(save_config(cfg, tmp_path / "roundtrip.yaml"))
    assert asdict(reloaded) == asdict(cfg)

    cfg.output_dir = str(tmp_path / "ilids_run")
    cfg.model.ckpt_path = None
    cfg.model.num_classes = 4
    cfg.model.embed_dim, cfg.model.depth, cfg.model.num_heads, cfg.model.anchor_layer = 64, 2, 4, 1
    cfg.model.pred_dim, cfg.model.pred_depth, cfg.model.pred_heads, cfg.model.part_dim = 32, 2, 4, 16
    cfg.data.t = 4
    model = build_model(cfg)
    trainer = ELPWMTrainer(cfg=cfg, model=model, device=torch.device("cpu"))

    x = torch.randn(4, 4, 3, 256, 128)
    masks = [sample_clip_masks(seq_len=4) for _ in range(4)]
    batch = {
        "x_clean": x, "x_aug": x.clone(),
        "context_mask": torch.stack([m["context_mask"] for m in masks]),
        "target_mask": torch.stack([m["target_mask"] for m in masks]),
        "m_valid": torch.stack([m["target_mask"] for m in masks]),
        "patch_valid": torch.ones((4, 4, 21 * 10), dtype=torch.bool),
        "stripe_visible": torch.ones((4, 4, 4), dtype=torch.float32),
        "mode_id": torch.tensor([m["mode_id"] for m in masks], dtype=torch.long),
        "pids": torch.tensor([0, 0, 1, 1], dtype=torch.long),
    }
    metrics = train_one_step(
        trainer.model, trainer.anchor, trainer.criterion, trainer.optimizer,
        batch, epoch=6, device=trainer.device, amp_dtype=trainer.amp_dtype,
        grad_clip=cfg.optim.grad_clip, use_wm_loss=trainer.use_wm_loss,
        use_anchor_loss=trainer.use_anchor_loss, gamma_warmup_epochs=cfg.loss.voe_gamma_warmup_epochs,
        copypaste_prob=cfg.data.copypaste_prob, copypaste_persistent_prob=cfg.data.copypaste_persistent_prob,
        stride=cfg.model.stride, img_size=(cfg.data.image_height, cfg.data.image_width),
    )
    assert np.isfinite(metrics["total"]) and metrics["wm"] > 0.0
    assert np.isfinite(metrics["vis"]) and np.isfinite(metrics["xview"])
