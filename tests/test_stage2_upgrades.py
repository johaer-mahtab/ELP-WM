"""Behavioral and integration tests for Stage 2 ELP-WM upgrades."""

from __future__ import annotations

from dataclasses import asdict

import pytest
import torch

from src.datasets import apply_batch_copypaste_occlusion, sample_clip_masks
from src.engine.config import load_config
from src.engine.trainer import ELPWMTrainer, train_one_step
from src.losses import ELPWMCompositeLoss
from src.models import ELPWMModel, VoESurpriseAggregator, VoETemporalRefiner, build_model


def test_temporal_refiner_zero_init_t1_bypass_tracklet_global_and_grads() -> None:
    torch.manual_seed(3)
    refiner = VoETemporalRefiner(embed_dim=32, num_slots=5, hidden_dim=16, num_heads=4)
    m_base = torch.randn(2, 5, 32, requires_grad=True)

    u_t1 = torch.randn(2, 1, 5, 32, requires_grad=True)
    logits_t1 = torch.zeros(2, 1, 5)
    assert torch.equal(refiner(u_t1, m_base, logits_t1), m_base)

    u_t4 = torch.randn(2, 4, 5, 32, requires_grad=True)
    logits_t4 = torch.randn(2, 4, 5)
    out_zero = refiner(u_t4, m_base, logits_t4)
    assert out_zero.dtype == torch.float32
    assert torch.equal(out_zero, m_base)

    (out_zero * torch.randn_like(out_zero)).sum().backward()
    assert refiner.out_proj.weight.grad is not None and refiner.out_proj.weight.grad.abs().max() > 0.0
    with torch.no_grad():
        refiner.out_proj.weight.add_(0.05 * refiner.out_proj.weight.grad)
    refiner.zero_grad()

    u_bf16 = torch.randn(2, 4, 5, 32, dtype=torch.bfloat16, requires_grad=True)
    m_bf16 = torch.randn(2, 5, 32, dtype=torch.bfloat16, requires_grad=True)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out_amp = refiner(u_bf16, m_bf16, logits_t4.to(torch.bfloat16))
    assert out_amp.dtype == torch.float32
    (out_amp * torch.randn_like(out_amp)).sum().backward()
    for name, p in refiner.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"bad grad on {name}"
        assert p.grad.abs().max() > 0.0, f"zero grad on {name}"

    model = ELPWMModel(
        variant="A4_full", num_classes=6, stride=16, anchor_layer=1, embed_dim=32, depth=2,
        num_heads=4, pred_dim=16, pred_depth=2, pred_heads=2, part_dim=16, img_size=(64, 32),
        pool_mode="attn", salience_mode="per_slot_mlp", per_part_heads=True,
        use_visibility_head=True, temporal_refiner=True, temporal_dim=32, temporal_heads=4,
    )
    model.eval()
    with torch.no_grad():
        res = model.extract_tracklet(torch.randn(16, 3, 64, 32), t_chunk=8, eval_mode="tracklet_global")
    assert res["f_hat_id"].shape == (96,) and torch.isfinite(res["f_hat_id"]).all()


def test_visibility_head_and_dual_signal_reliability() -> None:
    torch.manual_seed(7)
    voe = VoESurpriseAggregator(
        embed_dim=32, num_parts=4, g_min=0.25, r_min=0.05,
        salience_mode="per_slot_mlp", surprise_mode="cosine", use_visibility_head=True,
    )
    assert voe.vis_head is not None
    u = torch.randn(2, 4, 5, 32)
    with torch.no_grad():
        out_init = voe(u, u_hat_lofo=u.detach(), voe_gamma_enabled=True)
        assert out_init["vis_logits"] is not None and out_init["vis_logits"].shape == (2, 4, 4)
        assert (torch.sigmoid(out_init["vis_logits"]) > 0.80).all()

        out_t1 = voe(u[:, :1], voe_gamma_enabled=True)
        assert out_t1["vis_logits"] is not None and out_t1["vis_logits"].shape == (2, 1, 4)
        assert (out_t1["r_s"] >= 0.05).all() and (out_t1["r_s"] <= 1.0).all()

        # Drive vis_head linearly by u[..., 0]: negative x -> occluded, positive x -> clean.
        for mod in voe.vis_head:
            mod[0].weight.zero_()
            mod[0].bias.zero_()
            mod[0].weight[0, 0] = 5.0
            mod[2].weight.zero_()
            mod[2].weight[0, 0] = 2.0
            mod[2].bias.fill_(-5.0)
        u_sep = torch.zeros(2, 4, 5, 32)
        u_sep[:, :, 0, 0] = 1.0
        u_sep[0, :, 1:, 0] = -1.0  # vis_logits << 0
        u_sep[1, :, 1:, 0] = 3.0   # vis_logits >> 0
        out_sep = voe(u_sep, u_hat_lofo=u_sep, voe_gamma_enabled=True)
    assert (out_sep["e_tm"] < 1e-4).all()
    assert (out_sep["vis_logits"][0] < -4.0).all() and (out_sep["vis_logits"][1] > 4.0).all()
    assert (out_sep["r_s"][0] < 0.15).all()
    assert (out_sep["r_s"][1] > 0.80).all()


def test_copypaste_occlusion_preserves_frame_split_targets_and_uses_other_pids() -> None:
    torch.manual_seed(11)
    x_clean = torch.zeros(4, 4, 3, 64, 32)
    x_clean[:2] = 0.25   # pid 0
    x_clean[2:] = 0.75   # pid 1
    target_mask = torch.zeros(4, 4, 5, dtype=torch.bool)
    target_mask[0, 2, :] = True
    target_mask[1, 3, :] = True
    target_mask[2, 1, 1:3] = True
    data = {
        "x_clean": x_clean,
        "x_aug": x_clean.clone(),
        "target_mask": target_mask,
        "m_valid": target_mask.clone(),
        "patch_valid": torch.ones(4, 4, 8, dtype=torch.bool),
        "stripe_visible": torch.ones(4, 4, 4, dtype=torch.float32),
        "mode_id": torch.tensor([0, 1, 2, 2], dtype=torch.long),
        "pids": torch.tensor([0, 0, 1, 1], dtype=torch.long),
    }
    out = apply_batch_copypaste_occlusion(
        data, stride=16, img_size=(64, 32), p_copypaste=1.0, persistent_prob=0.5,
    )
    assert not torch.equal(out["x_aug"], data["x_aug"])
    assert (out["patch_valid"] == 0).any()
    assert (out["stripe_visible"] < 1.0).any()
    # Frame-Split target frames must stay untouched.
    assert torch.equal(out["x_aug"][0, 2], x_clean[0, 2])
    assert torch.equal(out["x_aug"][1, 3], x_clean[1, 3])
    # Donor pixels come strictly from pid != pid[b].
    assert torch.all((out["x_aug"][:2] == 0.25) | (out["x_aug"][:2] == 0.75))
    assert (out["x_aug"][:2] == 0.75).any()
    assert torch.all((out["x_aug"][2:] == 0.75) | (out["x_aug"][2:] == 0.25))
    assert (out["x_aug"][2:] == 0.25).any()


def test_xview_predictor_and_loss_semantics() -> None:
    torch.manual_seed(13)
    model = ELPWMModel(
        variant="A4_full", num_classes=6, stride=16, anchor_layer=1, embed_dim=32, depth=2,
        num_heads=4, pred_dim=16, pred_depth=2, pred_heads=2, part_dim=16, img_size=(64, 32),
        use_visibility_head=True, temporal_refiner=True, temporal_dim=32, temporal_heads=4,
        use_xview_wm=True,
    )
    assert model.predictor is not None
    u = torch.randn(4, 4, 5, 32)
    m_hat = model.predictor.forward_xview(u)
    assert m_hat.shape == (4, 5, 32) and torch.isfinite(m_hat).all()

    crit = ELPWMCompositeLoss(
        embed_dim=32, wm_target_weight=0.25, wm_warmup_epochs=5, lambda_vis=0.1, lambda_xview=0.15,
    )
    m_s = torch.randn(4, 5, 32, requires_grad=True)
    m_hat_req = m_hat.detach().clone().requires_grad_(True)
    base_out = {
        "logits": torch.randn(4, 6, requires_grad=True),
        "f_id": torch.randn(4, 96, requires_grad=True),
        "u": u, "u_hat_wm": torch.randn(4, 4, 5, 32, requires_grad=True),
        "z8": torch.randn(4, 4, 8, 32, requires_grad=True), "z8_anchor": torch.randn(4, 4, 8, 32),
        "m_s": m_s, "m_hat_xview": m_hat_req, "vis_logits": torch.randn(4, 4, 4, requires_grad=True),
    }
    pids = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    losses_ep5 = crit(base_out, pids, stripe_visible=torch.ones(4, 4, 4), epoch=5)
    assert losses_ep5["xview"].dtype == torch.float32 and losses_ep5["xview"] > 0.0
    losses_ep5["xview"].backward()
    assert m_s.grad is None
    assert m_hat_req.grad is not None and m_hat_req.grad.abs().max() > 0.0

    losses_ep0 = crit(base_out, pids, stripe_visible=torch.ones(4, 4, 4), epoch=0)
    assert losses_ep0["total"].item() == pytest.approx(
        (losses_ep0["id"] + 0.1 * losses_ep0["anchor"] + 0.1 * losses_ep0["vis"]).item(), abs=1e-5
    )
    losses_uniq = crit(base_out, torch.tensor([0, 1, 2, 3]), stripe_visible=torch.ones(4, 4, 4), epoch=5)
    assert losses_uniq["xview"].item() == 0.0


def test_stage2_end_to_end_grad_isolation_and_param_budget(tmp_path) -> None:
    torch.manual_seed(17)
    base = ELPWMModel(
        variant="A4_full", num_classes=6, pool_mode="attn", salience_mode="per_slot_mlp", per_part_heads=True,
    )
    s2 = ELPWMModel(
        variant="A4_full", num_classes=6, pool_mode="attn", salience_mode="per_slot_mlp", per_part_heads=True,
        use_visibility_head=True, temporal_refiner=True, temporal_dim=256, temporal_heads=4, use_xview_wm=True,
    )
    added = sum(p.numel() for p in s2.parameters()) - sum(p.numel() for p in base.parameters())
    assert 0 < added < 1_500_000

    cfg = load_config("src/configs/a4_full.yaml")
    cfg.output_dir = str(tmp_path / "s2_e2e")
    cfg.model.ckpt_path = None
    cfg.model.num_classes = 4
    cfg.model.embed_dim, cfg.model.depth, cfg.model.num_heads, cfg.model.anchor_layer = 32, 2, 4, 1
    cfg.model.pred_dim, cfg.model.pred_depth, cfg.model.pred_heads, cfg.model.part_dim = 16, 2, 2, 16
    cfg.model.temporal_dim, cfg.model.temporal_heads = 32, 4
    model = build_model(cfg)
    assert model.predictor is not None

    x = torch.randn(4, 4, 3, 256, 128)
    masks = [sample_clip_masks(seq_len=4) for _ in range(4)]
    pids = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    out = model.forward_train(
        x, x_clean=x,
        context_mask=torch.stack([m["context_mask"] for m in masks]),
        target_mask=torch.stack([m["target_mask"] for m in masks]),
    )
    crit = ELPWMCompositeLoss(
        embed_dim=32, wm_target_weight=0.25, wm_warmup_epochs=5,
        visibility_gated_part_loss=True, lambda_vis=0.1, lambda_xview=0.15,
    )
    crit(out, pids, stripe_visible=torch.ones(4, 4, 4), epoch=6)["id"].backward()
    for p in model.predictor.parameters():
        assert p.grad is None or p.grad.abs().max() == 0.0

    trainer = ELPWMTrainer(cfg=cfg, model=model, device=torch.device("cpu"))
    q_xview_before = model.predictor.q_xview.detach().clone()
    batch = {
        "x_clean": x, "x_aug": x.clone(),
        "context_mask": torch.stack([m["context_mask"] for m in masks]),
        "target_mask": torch.stack([m["target_mask"] for m in masks]),
        "m_valid": torch.stack([m["target_mask"] for m in masks]),
        "patch_valid": torch.ones(4, 4, 21 * 10, dtype=torch.bool),
        "stripe_visible": torch.ones(4, 4, 4, dtype=torch.float32),
        "mode_id": torch.tensor([m["mode_id"] for m in masks], dtype=torch.long),
        "pids": pids,
    }
    metrics = train_one_step(
        trainer.model, trainer.anchor, trainer.criterion, trainer.optimizer,
        batch, epoch=6, device=trainer.device, amp_dtype=trainer.amp_dtype,
        grad_clip=cfg.optim.grad_clip, use_wm_loss=True, use_anchor_loss=True,
        gamma_warmup_epochs=cfg.loss.voe_gamma_warmup_epochs,
        copypaste_prob=1.0, copypaste_persistent_prob=0.5,
        stride=cfg.model.stride, img_size=(cfg.data.image_height, cfg.data.image_width),
    )
    assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values())
    assert not torch.equal(model.predictor.q_xview.detach(), q_xview_before)


def test_a4_full_and_ilids_yaml_stage2_parity() -> None:
    mars = load_config("src/configs/a4_full.yaml")
    ilids = load_config("src/configs/a4_full_ilids.yaml")
    mars_m, ilids_m = asdict(mars.model), asdict(ilids.model)
    mars_m.pop("num_classes")
    ilids_m.pop("num_classes")
    assert mars_m == ilids_m
    for k in ("color_jitter_hue", "image_height", "image_width", "asymmetric_jitter", "mask_probs", "copypaste_prob", "copypaste_persistent_prob"):
        assert getattr(mars.data, k) == getattr(ilids.data, k)
    assert asdict(mars.loss) == asdict(ilids.loss)
    for k in ("warmup_epochs", "weight_decay", "min_lr_ratio", "grad_clip", "amp", "ema_decay", "layer_decay"):
        assert getattr(mars.optim, k) == getattr(ilids.optim, k)
    mars_e, ilids_e = asdict(mars.eval), asdict(ilids.eval)
    mars_e.pop("benchmarks")
    ilids_e.pop("benchmarks")
    assert mars_e == ilids_e
