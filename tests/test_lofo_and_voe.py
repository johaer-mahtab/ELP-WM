"""Unit tests for zero-leakage LOFO/WM predictor, VoE gating, and tracklet chunking."""

from __future__ import annotations

import pytest
import torch

from src.models import ELPWMModel, LatentPredictor, VARIANT_SPECS, VoESurpriseAggregator


def test_lofo_zero_leakage_across_all_4_layers() -> None:
    torch.manual_seed(0)
    pred = LatentPredictor(embed_dim=32, pred_dim=16, depth=4, num_heads=2, num_tokens_per_frame=5)
    pred.eval()

    u = torch.randn(2, 4, 5, 32, requires_grad=True)
    u_hat = pred.forward_lofo(u)
    assert u_hat.shape == (2, 4, 5, 32)

    # 1. Input perturbation test: corrupting frame t must NOT alter u_hat[:, t].
    for t in range(4):
        u_pert = u.detach().clone()
        u_pert[:, t] += 1000.0
        u_hat_pert = pred.forward_lofo(u_pert)
        assert torch.equal(u_hat[:, t].detach(), u_hat_pert[:, t])
        other = [s for s in range(4) if s != t]
        assert not torch.allclose(u_hat[:, other].detach(), u_hat_pert[:, other])

    # 2. Exact autograd Jacobian check: d(u_hat[:, t]) / d(u[:, t]) == 0.
    for t in range(4):
        u_jac = u.detach().clone().requires_grad_(True)
        out = pred.forward_lofo(u_jac)
        out[0, t].sum().backward()
        assert u_jac.grad is not None
        assert u_jac.grad[0, t].abs().max().item() == 0.0
        other = [s for s in range(4) if s != t]
        assert u_jac.grad[0, other].abs().max().item() > 0.0


def test_forward_masked_zero_leakage_and_no_nans() -> None:
    torch.manual_seed(1)
    pred = LatentPredictor(embed_dim=32, pred_dim=16, depth=4, num_heads=2, num_tokens_per_frame=5)
    pred.eval()

    # Uneven batch: P2F, LOFO, and Part-Stripe masks in one batch.
    ctx = torch.zeros(3, 4, 5, dtype=torch.bool)
    tgt = torch.zeros(3, 4, 5, dtype=torch.bool)
    ctx[0, :2, :] = True
    tgt[0, 2:, :] = True
    ctx[1, [1, 2, 3], :] = True
    tgt[1, 0, :] = True
    ctx[2, :, :] = True
    ctx[2, 1:3, 1:3] = False
    tgt[2, 1:3, 1:3] = True

    u = torch.randn(3, 4, 5, 32, requires_grad=True)
    u_hat = pred.forward_masked(u, ctx, tgt)
    assert torch.isfinite(u_hat).all()

    u_pert = u.detach().clone()
    u_pert[tgt] += 1000.0
    assert torch.equal(u_hat[tgt].detach(), pred.forward_masked(u_pert, ctx, tgt)[tgt])

    u_hat[tgt].sum().backward()
    assert u.grad is not None
    assert torch.isfinite(u.grad).all()
    assert u.grad[tgt].abs().max().item() == 0.0
    assert u.grad[ctx].abs().max().item() > 0.0


def test_voe_t1_bypass_and_ln_nf_stability() -> None:
    voe = VoESurpriseAggregator(embed_dim=32, num_parts=4)
    assert sum(p.numel() for p in voe.ln_nf.parameters()) == 0

    u_one = torch.randn(2, 1, 5, 32)
    out_one = voe(u_one)
    assert torch.equal(out_one["m_s"], u_one[:, 0])
    assert torch.equal(out_one["r_s"], torch.ones(2, 4))
    assert torch.equal(out_one["e_tm"], torch.zeros(2, 1, 5))
    assert torch.equal(out_one["alpha_tm"], torch.ones(2, 1, 5))
    assert torch.equal(out_one["g_tm"], torch.ones(2, 1, 5))

    # Finite gradient at exact equality u_hat_lofo == u.
    u = torch.randn(2, 3, 5, 32, requires_grad=True)
    out_eq = voe(u, u_hat_lofo=u.detach().clone(), voe_gamma_enabled=True)
    (out_eq["e_tm"].sum() + out_eq["m_s"].sum()).backward()
    assert u.grad is not None and torch.isfinite(u.grad).all()


def test_voe_salience_guard_anti_inversion_under_majority_occlusion() -> None:
    voe = VoESurpriseAggregator(embed_dim=16, num_parts=4, gamma_init=2.0)
    with torch.no_grad():
        voe.w_q.weight.zero_()
        voe.w_q.weight[0, 0] = 3.0  # Feature dim 0 encodes visual salience.

    # Frame 0 is clean (high salience); frames 1..4 are occluded (low salience).
    # Because majority is occluded, LOFO predicts frame 0 poorly too -> high e_tm on all frames.
    u = torch.zeros(1, 5, 5, 16)
    u[:, 0, :, 0] = 4.0
    u[:, 0, :, 1] = -4.0
    u[:, 1:, :, 0] = -4.0
    u[:, 1:, :, 1] = 4.0
    u_hat = torch.zeros_like(u)
    u_hat[:, :, :, 0] = -4.0
    u_hat[:, :, :, 1] = 4.0
    u_hat[:, 0, :, 0] = -6.0  # Even higher surprise on the clean minority glimpse.

    out = voe(u, u_hat_lofo=u_hat, voe_gamma_enabled=True)
    alpha = out["alpha_tm"][0]  # [5, 5]
    assert (alpha[0] > alpha[1:].max(dim=0).values).all()


def test_stop_grad_blocks_id_to_predictor_and_chunked_t17() -> None:
    torch.manual_seed(2)
    model = ELPWMModel(
        variant="A4_full", num_classes=6, stride=16, anchor_layer=1,
        embed_dim=32, depth=2, num_heads=4, pred_dim=16, pred_depth=2,
        pred_heads=2, part_dim=16, img_size=(64, 32),
    )
    model.train()
    x = torch.randn(2, 4, 3, 64, 32)
    ctx = torch.zeros(2, 4, 5, dtype=torch.bool)
    ctx[:, :2] = True
    tgt = ~ctx

    out = model.forward_train(x, x_clean=x, context_mask=ctx, target_mask=tgt)
    (out["logits"].sum() + out["f_id"].sum()).backward()
    assert model.predictor is not None
    for p in model.predictor.parameters():
        assert p.grad is None or p.grad.abs().max().item() == 0.0

    # Verify WM loss path DOES train predictor.
    model.zero_grad()
    out2 = model.forward_train(x, x_clean=x, context_mask=ctx, target_mask=tgt)
    out2["u_hat_wm"][tgt].sum().backward()
    assert any(p.grad is not None and p.grad.abs().max().item() > 0.0 for p in model.predictor.parameters())

    # T=17 chunking (8 + 8 + 1) equivalence.
    model.eval()
    x17 = torch.randn(17, 3, 64, 32)
    with torch.no_grad():
        res = model.extract_tracklet(x17, t_chunk=8, eval_mode="chunked")
        c0 = model.forward_clip_eval(x17[:8].unsqueeze(0))
        c1 = model.forward_clip_eval(x17[8:16].unsqueeze(0))
        c2 = model.forward_clip_eval(x17[16:].unsqueeze(0))
        expected_f = (8 / 17) * c0["f_hat_id"][0] + (8 / 17) * c1["f_hat_id"][0] + (1 / 17) * c2["f_hat_id"][0]
        expected_r = (8 / 17) * c0["r_s"][0] + (8 / 17) * c1["r_s"][0] + (1 / 17) * c2["r_s"][0]
        res_uni = model.extract_tracklet(x17, t_chunk=8, eval_mode="uniform")
    assert res["e_tm"].shape == (17, 5)
    assert torch.equal(res["e_tm"][16], torch.zeros(5))
    assert torch.allclose(res["f_hat_id"], expected_f, atol=1e-6)
    assert torch.allclose(res["r_s"], expected_r, atol=1e-6)
    assert res_uni["e_tm"].shape == (8, 5)


@pytest.mark.parametrize("variant", tuple(VARIANT_SPECS.keys()))
def test_all_nine_variants_train_and_eval(variant: str) -> None:
    model = ELPWMModel(
        variant=variant, num_classes=4, stride=16, anchor_layer=1,
        embed_dim=32, depth=2, num_heads=4, pred_dim=16, pred_depth=2,
        pred_heads=2, part_dim=16, img_size=(64, 32),
    )
    x = torch.randn(2, 3, 3, 64, 32)
    ctx = torch.zeros(2, 3, 5, dtype=torch.bool)
    ctx[:, :2] = True
    tgt = ~ctx
    out = model.forward_train(x, x_clean=x, context_mask=ctx, target_mask=tgt)
    expected_dim = 32 if variant == "B0" else 32 + 4 * 16
    assert out["f_hat_id"].shape == (2, expected_dim)
    assert out["logits"].shape == (2, 4)

    model.eval()
    with torch.no_grad():
        tr = model.extract_tracklet(x[0, :1], t_chunk=8)
    assert tr["f_hat_id"].shape == (expected_dim,)
