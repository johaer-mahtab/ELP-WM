"""Unit tests for ViT-B/16 backbone, real checkpoint loading, anchor, and tokenizer."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.models import (
    ELPWMModel,
    EntityPartTokenizer,
    LatentPredictor,
    TruncatedFrozenAnchor,
    ViTBackbone,
    get_part_row_slices,
    interpolate_pos_embed,
)

CKPT_PATH = Path("src/backbone/jx_vit_base_p16_224-80ecf9dd.pth")


def test_interpolate_pos_embed_preserves_cls_and_shapes() -> None:
    pos = torch.randn(1, 197, 768)
    out_s12 = interpolate_pos_embed(pos, (21, 10))
    out_s16 = interpolate_pos_embed(pos, (16, 8))
    assert out_s12.shape == (1, 211, 768)
    assert out_s16.shape == (1, 129, 768)
    assert torch.equal(out_s12[:, :1], pos[:, :1])
    assert torch.equal(out_s16[:, :1], pos[:, :1])


@pytest.mark.parametrize("stride,expected_grid,expected_np", [(12, (21, 10), 210), (16, (16, 8), 128)])
def test_real_checkpoint_load_and_shapes(
    stride: int, expected_grid: tuple[int, int], expected_np: int
) -> None:
    assert CKPT_PATH.exists(), f"Missing checkpoint at {CKPT_PATH}"
    backbone = ViTBackbone(stride=stride)
    backbone.load_pretrained(str(CKPT_PATH))
    backbone.eval()

    assert backbone.grid_size == expected_grid
    assert backbone.num_patches == expected_np
    expected_params = 85_798_656 + (1 + expected_np - 197) * 768
    assert sum(p.numel() for p in backbone.parameters()) == expected_params

    x = torch.randn(1, 2, 3, 256, 128)
    with torch.no_grad():
        out = backbone(x)
    assert out["z8"].shape == (1, 2, expected_np, 768)
    assert out["cls"].shape == (1, 2, 768)
    assert out["patch_grid"].shape == (1, 2, expected_grid[0], expected_grid[1], 768)


def test_zero_camera_sie_and_param_counts() -> None:
    backbone = ViTBackbone(stride=12)
    param_names = [n for n, _ in backbone.named_parameters()]
    assert not any("cam" in n.lower() or "sie" in n.lower() for n in param_names)

    anchor = TruncatedFrozenAnchor(stride=12, anchor_layer=8)
    assert len(anchor.blocks) == 9
    assert not hasattr(anchor, "norm")
    assert not hasattr(anchor, "head")
    assert sum(p.numel() for p in anchor.parameters()) == 64_533_504 + (211 - 197) * 768

    predictor = LatentPredictor()
    pred_params = sum(p.numel() for p in predictor.parameters())
    assert 7_600_000 <= pred_params <= 7_750_000

    model = ELPWMModel(variant="A4_full", ckpt_path=str(CKPT_PATH))
    trainable_names = [n for n, _ in model.named_parameters()]
    assert not any("anchor" in n for n in trainable_names)
    total_trainable = sum(p.numel() for p in model.parameters())
    assert 95_000_000 <= total_trainable <= 96_000_000
    assert not model.head.bnneck.bias.requires_grad
    grouped = sum(p.numel() for g in model.trainable_param_groups() for p in g["params"])
    assert grouped == sum(p.numel() for p in model.parameters() if p.requires_grad)


def test_anchor_exact_match_frozen_and_drop() -> None:
    backbone = ViTBackbone(stride=12)
    backbone.load_pretrained(str(CKPT_PATH))
    backbone.eval()

    anchor = TruncatedFrozenAnchor(stride=12, anchor_layer=8)
    anchor.load_pretrained(str(CKPT_PATH))
    anchor.to_anchor_device("cpu")

    # Calling train(True) must keep anchor strictly in eval() and frozen.
    anchor.train(True)
    assert anchor.training is False
    assert all(not p.requires_grad for p in anchor.parameters())

    x = torch.randn(1, 2, 3, 256, 128)
    with torch.no_grad():
        z8_bb = backbone(x)["z8"]
    z8_anc = anchor(x)
    assert z8_anc.dtype == torch.float32
    assert z8_anc.requires_grad is False
    assert torch.allclose(z8_bb, z8_anc, atol=1e-5, rtol=1e-5)

    # Synthetic copy_from_backbone test + ELPWMModel drop_anchor().
    small_model = ELPWMModel(
        variant="A1", num_classes=8, stride=16, anchor_layer=1,
        embed_dim=32, depth=2, num_heads=4, pred_dim=16, pred_depth=2,
        pred_heads=2, part_dim=16, img_size=(64, 32),
    )
    assert small_model.anchor is not None
    small_model.eval()
    x_small = torch.randn(2, 2, 3, 64, 32)
    with torch.no_grad():
        out_small = small_model.forward_train(x_small, x_clean=x_small)
    assert torch.allclose(out_small["z8"], out_small["z8_anchor"], atol=1e-6)
    small_model.drop_anchor()
    assert small_model.anchor is None


def test_tokenizer_part_slices_and_output() -> None:
    assert get_part_row_slices(12) == ((0, 5), (5, 10), (10, 16), (16, 21))
    assert get_part_row_slices(16) == ((0, 4), (4, 8), (8, 12), (12, 16))
    tok = EntityPartTokenizer(embed_dim=32, stride=12, num_parts=4)
    cls_tok = torch.randn(2, 3, 32)
    patch_grid = torch.randn(2, 3, 21, 10, 32)
    u = tok(cls_tok, patch_grid)
    assert u.shape == (2, 3, 5, 32)
