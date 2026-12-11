"""Behavioral tests for Stage 1 architectural, loss, and optimizer upgrades."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from src.losses import ELPWMCompositeLoss
from src.models import ELPWMModel, EntityPartTokenizer, LocalPartBranch, VoESurpriseAggregator
from src.train import _load_warm_start


@pytest.mark.parametrize("embed_dim", [32, 768])
def test_cosine_voe_separates_clean_and_occluded(embed_dim: int) -> None:
    torch.manual_seed(3)
    voe = VoESurpriseAggregator(
        embed_dim=embed_dim, num_parts=4, g_min=0.25, r_min=0.05,
        salience_mode="per_slot_mlp", surprise_mode="cosine",
    )
    u = torch.randn(2, 6, 5, embed_dim)
    u = u - u.mean(dim=-1, keepdim=True)
    u = F.normalize(u, p=2, dim=-1)
    perp = torch.randn_like(u)
    perp = perp - perp.mean(dim=-1, keepdim=True)
    perp = perp - (perp * u).sum(dim=-1, keepdim=True) * u
    perp = F.normalize(perp, p=2, dim=-1)

    cos_clean, cos_occ = 0.8, -0.5
    u_hat = torch.empty_like(u)
    u_hat[0] = cos_clean * u[0] + (1.0 - cos_clean**2) ** 0.5 * perp[0]
    u_hat[1] = cos_occ * u[1] + (1.0 - cos_occ**2) ** 0.5 * perp[1]

    with torch.no_grad():
        out = voe(u, u_hat_lofo=u_hat, voe_gamma_enabled=True)
    assert (out["r_s"][0] > 0.80).all()
    assert (out["r_s"][1] < 0.20).all()


def test_local_branch_zero_cross_stripe_leakage_and_legacy_warm_start(tmp_path: Path) -> None:
    torch.manual_seed(7)
    branch = LocalPartBranch(embed_dim=32, num_heads=4, stride=12, num_parts=4, patch_shift=False)
    branch.eval()
    pre_last = torch.randn(1, 2, 1 + 21 * 10, 32, requires_grad=True)
    out_base = branch(pre_last, (21, 10))
    (out_base["local_patch_grid"][:, :, 5:, :, :] ** 2).sum().backward()
    assert pre_last.grad is not None
    assert (pre_last.grad[:, :, 1 : 1 + 5 * 10, :] == 0.0).all()

    pert = pre_last.detach().clone()
    pert[:, :, 1 : 1 + 5 * 10, :] += 10.0
    with torch.no_grad():
        out_pert = branch(pert, (21, 10))
    assert torch.allclose(out_pert["local_patch_grid"][:, :, 5:], out_base["local_patch_grid"][:, :, 5:], atol=1e-6)
    assert torch.allclose(out_pert["local_part_cls"][:, :, 1:], out_base["local_part_cls"][:, :, 1:], atol=1e-6)

    kw = dict(variant="A4_full", num_classes=6, stride=16, anchor_layer=1, embed_dim=32, depth=2,
              num_heads=4, pred_dim=16, pred_depth=2, pred_heads=2, part_dim=16, img_size=(64, 32))
    legacy = ELPWMModel(**kw, local_branch=False)
    with torch.no_grad():
        for p in legacy.backbone.parameters():
            p.add_(0.25)
    ckpt = tmp_path / "legacy.pt"
    torch.save({"model": legacy.state_dict()}, ckpt)

    dst = ELPWMModel(**kw, local_branch=True)
    assert dst.local_branch is not None
    _load_warm_start(dst, str(ckpt))
    for k, v in dst.backbone.blocks[-1].state_dict().items():
        assert torch.allclose(dst.local_branch.block.state_dict()[k], v)
    for k, v in dst.backbone.norm.state_dict().items():
        assert torch.allclose(dst.local_branch.norm.state_dict()[k], v)


def test_soft_prior_tokenizer_smooth_center_and_grads() -> None:
    torch.manual_seed(11)
    tok = EntityPartTokenizer(embed_dim=32, stride=12, num_parts=4, pool_mode="soft_prior")
    assert tok.prior_scale is not None and tok.part_queries is not None and tok.k_proj is not None
    assert F.softplus(tok.prior_scale).item() == pytest.approx(2.0, abs=1e-5)

    eye_rows = torch.zeros(1, 1, 21, 10, 32)
    eye_rows[:, :, :, :, 0] = 1.0
    row_weights = torch.zeros(4, 21)
    with torch.no_grad():
        for r in range(21):
            probe = torch.zeros(1, 1, 21, 10, 32)
            probe[:, :, r, :, 0] = 1.0
            row_weights[:, r] = tok._pool_soft_prior(probe)[0, 0, :, 0]
    assert (row_weights > 0.0).all()
    peaks = row_weights.argmax(dim=-1).tolist()
    assert peaks[0] < peaks[1] < peaks[2] < peaks[3]

    cls_tok = torch.randn(2, 3, 32)
    patch_grid = torch.randn(2, 3, 21, 10, 32)
    loss1 = (tok(cls_tok, patch_grid) * torch.randn(2, 3, 5, 32)).sum()
    loss1.backward()
    assert tok.k_proj.weight.grad is not None and torch.isfinite(tok.k_proj.weight.grad).all()
    assert tok.k_proj.weight.grad.abs().max().item() > 0.0
    with torch.no_grad():
        tok.k_proj.weight.add_(0.05 * tok.k_proj.weight.grad)
    tok.zero_grad()
    loss2 = (tok(cls_tok, patch_grid) * torch.randn(2, 3, 5, 32)).sum()
    loss2.backward()
    assert tok.part_queries.grad is not None and torch.isfinite(tok.part_queries.grad).all()
    assert tok.part_queries.grad.abs().max().item() > 0.0


def test_tracklet_global_corruption_robustness_tta_and_zero_lofo_leakage() -> None:
    torch.manual_seed(19)
    model = ELPWMModel(
        variant="A4_full", num_classes=6, stride=16, anchor_layer=1, embed_dim=32, depth=2,
        num_heads=4, pred_dim=16, pred_depth=2, pred_heads=2, part_dim=16, img_size=(64, 32),
        g_min=0.25, r_min=0.05, pool_mode="soft_prior", salience_mode="per_slot_mlp",
        per_part_heads=True, local_branch=True, surprise_mode="cosine",
    )
    model.eval()
    assert model.predictor is not None

    def mean_lofo(u: torch.Tensor) -> torch.Tensor:
        t_len = u.shape[1]
        return (u.sum(dim=1, keepdim=True) - u) / max(1, t_len - 1)

    model.predictor.forward_lofo = mean_lofo  # type: ignore[method-assign]
    base = torch.randn(1, 3, 64, 32)
    x_clean = base.expand(16, -1, -1, -1).clone()
    x_corrupt = x_clean.clone()
    x_corrupt[8:] = base * -3.0 + 4.0 * torch.randn(8, 3, 64, 32)

    with torch.no_grad():
        ref = model.extract_tracklet(x_clean, t_chunk=8, eval_mode="tracklet_global")["f_hat_id"]
        res_global = model.extract_tracklet(x_corrupt, t_chunk=8, eval_mode="tracklet_global")
        res_chunk = model.extract_tracklet(x_corrupt, t_chunk=8, eval_mode="chunked")
        tta_a = model.extract_tracklet(x_corrupt, t_chunk=8, eval_mode="tracklet_global", flip_tta=True)
        tta_b = model.extract_tracklet(torch.flip(x_corrupt, dims=(-1,)), t_chunk=8, eval_mode="tracklet_global", flip_tta=True)

    sim_global = F.cosine_similarity(res_global["f_hat_id"], ref, dim=-1).item()
    sim_chunk = F.cosine_similarity(res_chunk["f_hat_id"], ref, dim=-1).item()
    assert sim_global > sim_chunk
    assert torch.allclose(tta_a["f_hat_id"], tta_b["f_hat_id"], atol=1e-5)
    assert torch.allclose(tta_a["r_s"], tta_b["r_s"], atol=1e-5)

    # Zero LOFO leakage: perturbing odd frame 5 must not alter even-window LOFO inputs/outputs.
    calls: list[torch.Tensor] = []
    def spy_lofo(u: torch.Tensor) -> torch.Tensor:
        calls.append(u.detach().clone())
        return mean_lofo(u)
    model.predictor.forward_lofo = spy_lofo  # type: ignore[method-assign]
    x_pert = x_corrupt.clone()
    x_pert[5] = torch.randn(3, 64, 32)
    with torch.no_grad():
        model.extract_tracklet(x_corrupt, t_chunk=8, eval_mode="tracklet_global")
        model.extract_tracklet(x_pert, t_chunk=8, eval_mode="tracklet_global")
    assert len(calls) == 4
    assert torch.allclose(calls[0], calls[2], atol=1e-6)
    assert not torch.allclose(calls[1], calls[3], atol=1e-4)
    assert torch.allclose(mean_lofo(calls[1])[:, 2], mean_lofo(calls[3])[:, 2], atol=1e-6)


def test_visibility_gated_part_loss_and_metric_losses() -> None:
    torch.manual_seed(23)
    pids = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    base_logit = torch.randn(1, 6).expand(4, 6)
    part_logits = [base_logit.clone().requires_grad_(True) for _ in range(4)]
    part_f_id = [torch.randn(4, 16, requires_grad=True) for _ in range(4)]
    model_out = {
        "logits": torch.randn(4, 6, requires_grad=True),
        "f_id": torch.randn(4, 80, requires_grad=True),
        "part_logits": part_logits,
        "part_f_id": part_f_id,
    }
    stripe_vis = torch.ones(4, 3, 4)
    stripe_vis[1::2, :, 1] = 0.0  # batch items 1,3 have stripe 1 erased; items 0,2 visible

    crit = ELPWMCompositeLoss(embed_dim=16, metric_loss="cosine_triplet", visibility_gated_part_loss=True)
    losses = crit(model_out, pids, stripe_visible=stripe_vis, use_wm_loss=False, use_anchor_loss=False)
    losses["total"].backward()
    g_vis = part_logits[1].grad[0].norm().item()
    g_occ = part_logits[1].grad[1].norm().item()
    assert g_occ < g_vis and g_occ == pytest.approx(0.1 * g_vis, rel=1e-4)

    for metric in ("cosine_triplet", "circle"):
        f_id = torch.randn(4, 80, requires_grad=True)
        logits = torch.randn(4, 6, requires_grad=True)
        pf = [torch.randn(4, 16, requires_grad=True) for _ in range(4)]
        pl = [torch.randn(4, 6, requires_grad=True) for _ in range(4)]
        c = ELPWMCompositeLoss(embed_dim=16, metric_loss=metric, visibility_gated_part_loss=True)
        out = c({"logits": logits, "f_id": f_id, "part_logits": pl, "part_f_id": pf}, pids,
                stripe_visible=stripe_vis, use_wm_loss=False, use_anchor_loss=False)
        assert out["total"].dtype == torch.float32 and torch.isfinite(out["total"])
        out["total"].backward()
        assert f_id.grad is not None and torch.isfinite(f_id.grad).all()


def test_layer_decay_monotonic_lrs_and_no_decay_prior_scale() -> None:
    model = ELPWMModel(
        variant="A4_full", num_classes=6, stride=16, anchor_layer=8, embed_dim=32, depth=12,
        num_heads=4, pred_dim=16, pred_depth=2, pred_heads=2, part_dim=16, img_size=(64, 32),
        pool_mode="soft_prior", local_branch=True,
    )
    groups = model.trainable_param_groups(backbone_lr=1e-4, head_lr=2.5e-4, weight_decay=0.02, layer_decay=0.85)
    lr_by_id = {id(p): g["lr"] for g in groups for p in g["params"]}
    wd_by_id = {id(p): g["weight_decay"] for g in groups for p in g["params"]}

    assert lr_by_id[id(model.backbone.patch_embed.proj.weight)] == pytest.approx(1e-4 * (0.85 ** 12))
    block_lrs = [lr_by_id[id(model.backbone.blocks[i].attn.qkv.weight)] for i in range(12)]
    assert all(block_lrs[i] < block_lrs[i + 1] for i in range(11))
    assert block_lrs[-1] == pytest.approx(1e-4)
    assert lr_by_id[id(model.backbone.norm.weight)] == pytest.approx(1e-4)
    assert model.local_branch is not None
    assert lr_by_id[id(model.local_branch.block.attn.qkv.weight)] == pytest.approx(1e-4)
    assert model.head.classifier is not None
    assert lr_by_id[id(model.head.classifier.weight)] == pytest.approx(2.5e-4)
    assert model.tokenizer is not None and model.tokenizer.prior_scale is not None
    assert wd_by_id[id(model.tokenizer.prior_scale)] == 0.0
