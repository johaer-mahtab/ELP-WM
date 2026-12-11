"""Pure PyTorch SDPA ViT-B/16 backbone and truncated frozen anchor.

Pipeline role:
- `ViTBackbone` encodes tracklet frames `[B, T, 3, H, W]` into intermediate
  `blocks[anchor_layer]` patch tokens `z8` (`[B, T, N_p, D]`) for dense
  anchoring, plus final normalized `cls` (`[B, T, D]`) and spatial
  `patch_grid` (`[B, T, H_p, W_p, D]`) tokens without camera SIE embeddings.
- `TruncatedFrozenAnchor` holds a frozen `blocks.0..anchor_layer` copy of
  the pretrained ViT-B/16 checkpoint (`torch.float16` on CUDA, `float32` on CPU)
  and produces `z8_anchor` (`[B, T, N_p, D]`) under `torch.no_grad()`.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def _compute_grid_size(img_size: tuple[int, int], patch_size: int, stride: int) -> tuple[int, int]:
    h_p = (img_size[0] - patch_size) // stride + 1
    w_p = (img_size[1] - patch_size) // stride + 1
    if h_p <= 0 or w_p <= 0:
        raise ValueError(f"Invalid grid size {(h_p, w_p)} for {img_size=}, {patch_size=}, {stride=}.")
    return (h_p, w_p)


def interpolate_pos_embed(pos_embed: Tensor, grid_size: tuple[int, int]) -> Tensor:
    """2D bicubic-interpolate ViT positional embeddings while preserving CLS.

    Inputs:
    - pos_embed: `[1, 1 + H_src * W_src, D]` (e.g. `[1, 197, 768]`).
    - grid_size: Target `(H_p, W_p)` spatial patch grid.

    Outputs:
    - `[1, 1 + H_p * W_p, D]` tensor matching `pos_embed.dtype`.
    """
    cls_pos, patch_pos = pos_embed[:, :1], pos_embed[:, 1:]
    num_patches = patch_pos.shape[1]
    src_side = math.isqrt(num_patches)
    if src_side * src_side != num_patches:
        raise ValueError(f"Expected square source patch grid, got {num_patches} patches.")
    if (src_side, src_side) == tuple(grid_size):
        return pos_embed.clone()

    dim = patch_pos.shape[-1]
    grid = patch_pos.reshape(1, src_side, src_side, dim).permute(0, 3, 1, 2)
    resized = F.interpolate(
        grid.float(), size=tuple(grid_size), mode="bicubic", align_corners=False
    ).to(dtype=pos_embed.dtype)
    patch_out = resized.permute(0, 2, 3, 1).reshape(1, grid_size[0] * grid_size[1], dim)
    return torch.cat([cls_pos, patch_out], dim=1)


class DropPath(nn.Module):
    """Stochastic depth per sample for residual transformer branches."""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: Tensor) -> Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        mask = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep).div_(keep)
        return x * mask


class PatchEmbed(nn.Module):
    """2D strided patch convolution `[N, 3, H, W] -> [N, N_p, D]`."""

    def __init__(self, img_size: tuple[int, int], patch_size: int, stride: int, embed_dim: int) -> None:
        super().__init__()
        self.grid_size = _compute_grid_size(img_size, patch_size, stride)
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.proj = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=stride)

    def forward(self, x: Tensor) -> Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class ViTAttention(nn.Module):
    """Multi-head self-attention backed by PyTorch `scaled_dot_product_attention`."""

    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"embed_dim {dim} must be divisible by num_heads {num_heads}.")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        bsz, seq_len, dim = x.shape
        q, k, v = (
            self.qkv(x)
            .reshape(bsz, seq_len, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        attn_out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        return self.proj(attn_out.transpose(1, 2).reshape(bsz, seq_len, dim))


class ViTMLP(nn.Module):
    """Two-layer GELU feed-forward network matching `timm` ViT-B/16 keys."""

    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim, bias=True)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(self.act(self.fc1(x)))


class ViTBlock(nn.Module):
    """Pre-LN Transformer block with SDPA self-attention and residual DropPath."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float, drop_path: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = ViTAttention(dim, num_heads)
        self.drop_path1 = DropPath(drop_path)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = ViTMLP(dim, int(dim * mlp_ratio))
        self.drop_path2 = DropPath(drop_path)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.drop_path1(self.attn(self.norm1(x)))
        return x + self.drop_path2(self.mlp(self.norm2(x)))


def _load_raw_state_dict(ckpt_path: str) -> dict[str, Tensor]:
    raw: Any = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if isinstance(raw, dict):
        if isinstance(raw.get("state_dict"), dict):
            raw = raw["state_dict"]
        elif isinstance(raw.get("model"), dict):
            raw = raw["model"]
    if not isinstance(raw, dict):
        raise TypeError(f"Unsupported checkpoint payload type: {type(raw)}")
    return dict(raw)


def _embed_tokens(patch_embed: PatchEmbed, cls_token: Tensor, pos_embed: Tensor, x: Tensor) -> Tensor:
    bsz, seq_len, channels, height, width = x.shape
    patches = patch_embed(x.reshape(bsz * seq_len, channels, height, width))
    cls_tok = cls_token.expand(bsz * seq_len, -1, -1)
    return torch.cat([cls_tok, patches], dim=1) + pos_embed


class ViTBackbone(nn.Module):
    """Pure PyTorch SDPA ViT-B/16 encoder with zero camera SIE embeddings.

    Inputs:
    - x: `[B, T, 3, H, W]` normalized frame tensor.

    Outputs:
    - dict with `"z8"` `[B, T, N_p, D]`, `"cls"` `[B, T, D]`, `"patch_grid"`
      `[B, T, H_p, W_p, D]`, and `"pre_last"` `[B, T, 1 + N_p, D]`.
    """

    def __init__(self, img_size: tuple[int, int] = (256, 128), patch_size: int = 16, stride: int = 12,
                 embed_dim: int = 768, depth: int = 12, num_heads: int = 12, mlp_ratio: float = 4.0,
                 anchor_layer: int = 8, drop_path_rate: float = 0.0) -> None:
        super().__init__()
        if not (0 <= anchor_layer < depth):
            raise ValueError(f"anchor_layer={anchor_layer} out of range for depth={depth}.")
        self.img_size = tuple(img_size)
        self.patch_size = patch_size
        self.stride = stride
        self.embed_dim = embed_dim
        self.depth = depth
        self.anchor_layer = anchor_layer

        self.patch_embed = PatchEmbed(self.img_size, patch_size, stride, embed_dim)
        self.grid_size = self.patch_embed.grid_size
        self.num_patches = self.patch_embed.num_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + self.num_patches, embed_dim))
        dpr = torch.linspace(0, drop_path_rate, depth).tolist()
        self.blocks = nn.ModuleList([ViTBlock(embed_dim, num_heads, mlp_ratio, dpr[i]) for i in range(depth)])
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)

    def load_pretrained(self, ckpt_path: str) -> None:
        sd = _load_raw_state_dict(ckpt_path)
        filtered = {k: v for k, v in sd.items() if not k.startswith("head.")}
        filtered["pos_embed"] = interpolate_pos_embed(filtered["pos_embed"], self.grid_size)
        missing, unexpected = self.load_state_dict(filtered, strict=False)
        if missing or unexpected:
            raise RuntimeError(f"ViTBackbone mismatch: missing={missing}, unexpected={unexpected}")

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        bsz, seq_len = x.shape[:2]
        tokens = _embed_tokens(self.patch_embed, self.cls_token, self.pos_embed, x)
        z8: Tensor | None = None
        pre_last: Tensor | None = None
        for idx, blk in enumerate(self.blocks):
            if idx == self.depth - 1:
                pre_last = tokens
            tokens = blk(tokens)
            if idx == self.anchor_layer:
                z8 = tokens[:, 1:]
        tokens = self.norm(tokens)
        assert z8 is not None and pre_last is not None
        h_p, w_p = self.grid_size
        return {
            "z8": z8.reshape(bsz, seq_len, self.num_patches, self.embed_dim),
            "cls": tokens[:, 0].reshape(bsz, seq_len, self.embed_dim),
            "patch_grid": tokens[:, 1:].reshape(bsz, seq_len, h_p, w_p, self.embed_dim),
            "pre_last": pre_last.reshape(bsz, seq_len, 1 + self.num_patches, self.embed_dim),
        }


class TruncatedFrozenAnchor(nn.Module):
    """Training-only frozen ViT anchor truncated at `blocks[anchor_layer]`.

    Inputs:
    - x_clean: `[B, T, 3, H, W]` un-jittered, un-erased clip tensor.

    Outputs:
    - `z8_anchor`: FP32 tensor of shape `[B, T, N_p, D]`.
    """

    def __init__(self, img_size: tuple[int, int] = (256, 128), patch_size: int = 16, stride: int = 12,
                 embed_dim: int = 768, anchor_layer: int = 8, num_heads: int = 12, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.img_size = tuple(img_size)
        self.patch_size = patch_size
        self.stride = stride
        self.embed_dim = embed_dim
        self.anchor_layer = anchor_layer

        self.patch_embed = PatchEmbed(self.img_size, patch_size, stride, embed_dim)
        self.grid_size = self.patch_embed.grid_size
        self.num_patches = self.patch_embed.num_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + self.num_patches, embed_dim))
        self.blocks = nn.ModuleList([ViTBlock(embed_dim, num_heads, mlp_ratio, 0.0) for _ in range(anchor_layer + 1)])
        self.requires_grad_(False)
        super().train(False)

    def train(self, mode: bool = True) -> TruncatedFrozenAnchor:
        return super().train(False)

    def to_anchor_device(self, device: torch.device | str, dtype: torch.dtype | None = None) -> TruncatedFrozenAnchor:
        dev = torch.device(device)
        if dev.type != "cuda":
            target_dtype = torch.float32
        elif dtype is not None:
            target_dtype = dtype
        elif torch.cuda.is_bf16_supported():
            target_dtype = torch.bfloat16
        else:
            target_dtype = torch.float16
        self.to(device=dev, dtype=target_dtype)
        self.requires_grad_(False)
        return super().train(False)

    def load_pretrained(self, ckpt_path: str) -> None:
        sd = _load_raw_state_dict(ckpt_path)
        keep_prefixes = tuple(f"blocks.{i}." for i in range(self.anchor_layer + 1))
        filtered = {
            k: v for k, v in sd.items()
            if k in ("cls_token", "pos_embed") or k.startswith("patch_embed.") or k.startswith(keep_prefixes)
        }
        filtered["pos_embed"] = interpolate_pos_embed(filtered["pos_embed"], self.grid_size)
        self.load_state_dict(filtered, strict=True)
        self.requires_grad_(False)
        super().train(False)

    def copy_from_backbone(self, backbone: ViTBackbone) -> None:
        if self.anchor_layer >= len(backbone.blocks):
            raise ValueError("Anchor depth exceeds backbone depth.")
        self.patch_embed.load_state_dict(backbone.patch_embed.state_dict())
        self.cls_token.data.copy_(backbone.cls_token.data)
        self.pos_embed.data.copy_(backbone.pos_embed.data)
        for idx in range(self.anchor_layer + 1):
            self.blocks[idx].load_state_dict(backbone.blocks[idx].state_dict())
        self.requires_grad_(False)
        super().train(False)

    @torch.no_grad()
    def forward(self, x_clean: Tensor) -> Tensor:
        bsz, seq_len = x_clean.shape[:2]
        x_in = x_clean.to(device=self.pos_embed.device, dtype=self.pos_embed.dtype)
        tokens = _embed_tokens(self.patch_embed, self.cls_token, self.pos_embed, x_in)
        for blk in self.blocks:
            tokens = blk(tokens)
        return tokens[:, 1:].reshape(bsz, seq_len, self.num_patches, self.embed_dim).float()
