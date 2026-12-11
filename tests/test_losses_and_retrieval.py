"""Unit tests for ELP-WM losses and retrieval matching/ranking.

Pipeline role:
    Verifies mathematical correctness, gradient isolation, numerical safety,
    and evaluation protocol compliance for src/losses/ and src/retrieval/.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest
import torch
import torch.nn.functional as F

from src.losses import (
    BatchHardTripletLoss,
    DenseAnchorLoss,
    ELPWMCompositeLoss,
    LabelSmoothedCrossEntropy,
    WorldModelTransitionLoss,
    get_lambda_wm,
    is_voe_gamma_active,
)
from src.retrieval import (
    aggregate_split_metrics,
    compute_similarity_matrix,
    evaluate_reid,
    split_and_normalize_blocks,
)


def test_hand_ranked_gallery_exclusions_and_distractors() -> None:
    """Verify junk and same-ID/same-cam are removed BEFORE scoring, keeping 0000."""
    # Query 0: pid=1, cam=1. Gallery:
    #   g0: pid=-1 (00-1 junk), cam=2, sim=0.99 -> excluded
    #   g1: pid=1, cam=1 (same-ID/same-cam), sim=0.95 -> excluded
    #   g2: pid=1, cam=2 (valid match), sim=0.90 -> rank 1 (prec 1/1)
    #   g3: pid=0, cam=2 (0000 distractor), sim=0.85 -> rank 2 (retained!)
    #   g4: pid=1, cam=3 (valid match), sim=0.80 -> rank 3 (prec 2/3)
    #   g5: pid=2, cam=2 (negative), sim=0.50 -> rank 4
    # Query 1: pid=9, cam=1 -> only same-cam gallery match -> skipped cleanly.
    sim = torch.tensor(
        [
            [0.99, 0.95, 0.90, 0.85, 0.80, 0.50, 0.10],
            [0.99, 0.20, 0.10, 0.30, 0.40, 0.50, 0.95],
        ],
        dtype=torch.float32,
    )
    q_pids = [1, 9]
    q_camids = [1, 1]
    g_pids = [-1, 1, 1, 0, 1, 2, 9]
    g_camids = [2, 1, 2, 2, 3, 2, 1]
    g_is_junk = [False, False, False, False, False, False, False]

    metrics = evaluate_reid(sim, q_pids, q_camids, g_pids, g_camids, g_is_junk, max_rank=5)
    expected_ap = (1.0 + 2.0 / 3.0) / 2.0
    assert metrics["num_valid_queries"] == 1
    assert metrics["rank1"] == pytest.approx(1.0, abs=1e-7)
    assert metrics["mAP"] == pytest.approx(expected_ap, abs=1e-7)

    # Explicitly flagging g3 as junk via g_is_junk removes it and lifts AP to 1.0.
    g_is_junk_flag = [False, False, False, True, False, False, False]
    metrics_no_dist = evaluate_reid(
        sim, q_pids, q_camids, g_pids, g_camids, g_is_junk_flag, max_rank=5
    )
    assert metrics_no_dist["mAP"] == pytest.approx(1.0, abs=1e-7)


def test_evaluate_reid_empty_valid_and_split_aggregation() -> None:
    """Verify zero valid queries and multi-split mean/std aggregation."""
    sim = [[0.8, 0.6]]
    res = evaluate_reid(sim, [1], [1], [1, 2], [1, 2])
    assert res["num_valid_queries"] == 0
    assert res["mAP"] == 0.0
    assert res["rank1"] == 0.0

    splits = [
        {"mAP": 0.6, "rank1": 0.7, "cmc": [0.7, 0.8]},
        {"mAP": 0.8, "rank1": 0.9, "cmc": [0.9, 1.0]},
    ]
    agg = aggregate_split_metrics(splits)
    assert agg["num_splits"] == 2
    assert agg["mAP_mean"] == pytest.approx(0.7, abs=1e-7)
    assert agg["mAP_std"] == pytest.approx(0.1, abs=1e-7)
    assert agg["rank1_mean"] == pytest.approx(0.8, abs=1e-7)
    assert agg["cmc_mean"] == pytest.approx([0.8, 0.9], abs=1e-7)


def test_pairwise_reliability_disjoint_occlusion_matching() -> None:
    """Verify block splitting, exact w_tilde_s(q,g), and occlusion resilience."""
    torch.manual_seed(0)
    q = torch.zeros(2, 1792)
    g = torch.zeros(2, 1792)

    # Identical global block (0.5 weight), parts 0..1 match on (q0, g0),
    # parts 2..3 are opposite (-1 cosine) on (q0, g0) due to occlusion.
    q[0, :768] = 1.0
    g[0, :768] = 1.0
    for s in range(4):
        sl = slice(768 + s * 256, 768 + (s + 1) * 256)
        q[0, sl] = 1.0
        g[0, sl] = 1.0 if s < 2 else -1.0

    # q1 / g1 random orthogonal-ish check for chunking equivalence
    q[1] = torch.randn(1792)
    g[1] = torch.randn(1792)

    q_rel = torch.tensor([[1.0, 1.0, 0.5, 0.5], [0.9, 0.6, 0.8, 0.5]])
    g_rel = torch.tensor([[1.0, 1.0, 0.5, 0.5], [0.5, 0.9, 0.5, 0.8]])

    sim_weighted = compute_similarity_matrix(q, g, q_rel, g_rel, chunk_size=256)
    sim_chunked = compute_similarity_matrix(q, g, q_rel, g_rel, chunk_size=1)
    assert torch.allclose(sim_weighted, sim_chunked, atol=1e-6)

    # Analytical verification on (0, 0):
    # r_q * r_g = [1, 1, 0.25, 0.25] -> sqrt = [1, 1, 0.5, 0.5], sum = 3.0
    # w_tilde = [1/3, 1/3, 1/6, 1/6]; part_cos = [1, 1, -1, -1]
    # part_sim = (1/3 + 1/3 - 1/6 - 1/6) = 1/3; total = 0.5*1 + 0.5*(1/3) = 2/3
    assert sim_weighted[0, 0].item() == pytest.approx(2.0 / 3.0, abs=1e-6)

    # Uniform weights (r=None) give 0.5*1 + 0.5*0 = 0.5 < 2/3.
    sim_uniform = compute_similarity_matrix(q, g, None, None)
    assert sim_uniform[0, 0].item() == pytest.approx(0.5, abs=1e-6)
    assert sim_weighted[0, 0] > sim_uniform[0, 0]

    # Check 768-d global-only B0 path and block normalizer
    f0, fp = split_and_normalize_blocks(q)
    assert f0.shape == (2, 768) and fp.shape == (2, 4, 256)
    assert torch.allclose(f0.norm(dim=-1), torch.ones(2), atol=1e-6)
    assert torch.allclose(fp.norm(dim=-1), torch.ones(2, 4), atol=1e-6)

    sim_b0 = compute_similarity_matrix(q[:, :768], g[:, :768])
    assert sim_b0[0, 0].item() == pytest.approx(1.0, abs=1e-6)


def test_anchor_loss_erased_patch_masking_and_stopgrad() -> None:
    """Verify L_anchor ignores erased patches, stops anchor grad, and handles empty masks."""
    z8 = torch.randn(2, 3, 6, 16, requires_grad=True)
    z8_anc = z8.detach().clone().requires_grad_(True)
    patch_valid = torch.ones(2, 3, 6, dtype=torch.bool)
    patch_valid[0, 1, :3] = False

    # Corrupt erased patches heavily; loss must remain 0.0 since valid patches match.
    with torch.no_grad():
        z8_corrupt = z8.clone()
        z8_corrupt[0, 1, :3] = -z8[0, 1, :3]
    z8_var = z8_corrupt.detach().clone().requires_grad_(True)

    loss_fn = DenseAnchorLoss()
    loss = loss_fn(z8_var, z8_anc, patch_valid)
    assert loss.item() == pytest.approx(0.0, abs=1e-6)
    loss.backward()
    assert z8_anc.grad is None
    assert torch.allclose(z8_var.grad[0, 1, :3], torch.zeros(3, 16), atol=1e-7)

    zero_loss = loss_fn(z8, z8_anc, torch.zeros_like(patch_valid))
    assert zero_loss.item() == 0.0


def test_wm_loss_ln_nf_invariance_and_zero_mask_safety() -> None:
    """Verify parameter-free LN_nf invariance, stop_grad on u, and empty mask safety."""
    loss_fn = WorldModelTransitionLoss(embed_dim=32)
    assert sum(p.numel() for p in loss_fn.parameters()) == 0

    torch.manual_seed(42)
    u_hat = torch.randn(2, 4, 5, 32, requires_grad=True)
    u = torch.randn(2, 4, 5, 32, requires_grad=True)
    m_valid = torch.zeros(2, 4, 5, dtype=torch.bool)
    m_valid[:, 2:, 1:] = True

    loss_orig = loss_fn(u_hat, u, m_valid)
    # Scaling & shifting u must produce identical LN_nf normalized target.
    loss_scaled = loss_fn(u_hat, u * 50.0 + 12.0, m_valid)
    assert loss_orig.item() == pytest.approx(loss_scaled.item(), abs=1e-5)

    loss_orig.backward()
    assert u.grad is None
    assert torch.allclose(u_hat.grad[:, :2], torch.zeros(2, 2, 5, 32), atol=1e-7)
    assert torch.isfinite(u_hat.grad).all()

    empty_loss = loss_fn(u_hat.detach(), u.detach(), torch.zeros_like(m_valid))
    assert empty_loss.item() == 0.0


def test_lambda_wm_and_gamma_warmup_schedules() -> None:
    """Verify 1-indexed lambda_wm ramp and VoE gamma activation epochs."""
    expected = {1: 0.0, 2: 0.0625, 3: 0.125, 4: 0.1875, 5: 0.25, 6: 0.25, 60: 0.25}
    for ep, val in expected.items():
        assert get_lambda_wm(ep, target_weight=0.25, warmup_epochs=5) == pytest.approx(val)
        assert is_voe_gamma_active(ep, gamma_warmup_epochs=5) is (ep > 5)
    assert get_lambda_wm(1, target_weight=0.25, warmup_epochs=1) == pytest.approx(0.25)


def test_batch_hard_triplet_coincident_embeddings_and_composite_loss() -> None:
    """Verify finite triplet gradients on coinciding embeddings and composite dict."""
    triplet = BatchHardTripletLoss(margin=0.3)
    # Coinciding embeddings across 2 classes: dist_sq == 0 -> safe sqrt avoids NaN.
    emb = torch.ones(4, 16, requires_grad=True)
    pids = torch.tensor([0, 0, 1, 1])
    loss = triplet(emb, pids)
    assert math.isclose(loss.item(), 0.3, abs_tol=1e-6)
    loss.backward()
    assert emb.grad is not None and torch.isfinite(emb.grad).all()

    # Single-class or all-unique batches have no valid triplets -> clean 0.0.
    assert triplet(emb.detach(), torch.tensor([0, 0, 0, 0])).item() == 0.0
    assert triplet(emb.detach(), torch.tensor([0, 1, 2, 3])).item() == 0.0

    # FP16 inputs to LabelSmoothedCrossEntropy must stay FP32 and finite.
    ce = LabelSmoothedCrossEntropy(epsilon=0.1)
    logits = torch.tensor([[2.0, 0.0, 0.0]], dtype=torch.float16)
    ce_val = ce(logits, torch.tensor([0]))
    assert ce_val.dtype == torch.float32
    expected_ce = -(
        0.9 * F.log_softmax(logits.float(), dim=-1)[0, 0]
        + 0.1 * F.log_softmax(logits.float(), dim=-1).mean()
    )
    assert ce_val.item() == pytest.approx(expected_ce.item(), abs=1e-5)

    comp = ELPWMCompositeLoss(embed_dim=16, wm_target_weight=0.25, wm_warmup_epochs=5)
    out = comp(
        {
            "logits": torch.randn(4, 8, requires_grad=True),
            "f_id": torch.randn(4, 32, requires_grad=True),
            "u": torch.randn(4, 3, 5, 16),
            "u_hat_wm": torch.randn(4, 3, 5, 16, requires_grad=True),
            "z8": torch.randn(4, 3, 6, 16, requires_grad=True),
            "z8_anchor": torch.randn(4, 3, 6, 16),
        },
        pids=pids,
        m_valid=torch.ones(4, 3, 5, dtype=torch.bool),
        patch_valid=torch.ones(4, 3, 6, dtype=torch.bool),
        epoch=3,
    )
    assert set(out.keys()) == {"total", "ce", "triplet", "id", "wm", "anchor", "lambda_wm"}
    assert out["lambda_wm"].item() == pytest.approx(0.125, abs=1e-7)
    expected_total = out["id"] + 0.125 * out["wm"] + 0.10 * out["anchor"]
    assert out["total"].item() == pytest.approx(expected_total.item(), abs=1e-6)
