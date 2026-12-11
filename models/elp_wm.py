"""End-to-end ELP-WM model assembling backbone, anchor, predictor, VoE, and head.

Pipeline role: unifies the 9 variants (`B0`..`S1`) over the camera-ID-free ViT-B/16
backbone, keeps `TruncatedFrozenAnchor` unregistered from trainable parameters,
and exposes `forward_train`, `forward_clip_eval`, and `extract_tracklet`.
"""

from __future__ import annotations

import inspect
from dataclasses import asdict, dataclass, is_dataclass
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from src.models.heads import SeparatedBNNeckHead
from src.models.local_branch import LocalPartBranch
from src.models.predictor import LatentPredictor
from src.models.tokenizer import EntityPartTokenizer
from src.models.tracklet_eval import extract_tracklet_features
from src.models.vit_backbone import TruncatedFrozenAnchor, ViTBackbone
from src.models.voe_aggregator import VoESurpriseAggregator


@dataclass(frozen=True)
class VariantSpec:
    head_mode: str; use_predictor: bool; use_temporal_baseline: bool; use_anchor: bool
    use_wm: bool; use_voe_attn: bool; use_latent_completion: bool


VARIANT_SPECS: dict[str, VariantSpec] = {
    "B0": VariantSpec("global", False, False, False, False, False, False),
    "B0_part": VariantSpec("part", False, False, False, False, False, False),
    "B1": VariantSpec("part", True, True, False, False, False, False),
    "A1": VariantSpec("part", True, True, True, False, False, False),
    "A2": VariantSpec("part", True, False, True, True, False, False),
    "A3": VariantSpec("part", True, False, True, True, False, False),
    "A4_attn": VariantSpec("part", True, False, True, True, True, False),
    "A4_full": VariantSpec("part", True, False, True, True, True, True),
    "S1": VariantSpec("part", True, False, True, True, True, True),
}

_NO_DECAY_TOKENS = (
    "bias", "norm", "ln_", "bnneck", "cls_token", "pos_embed",
    "e_part", "q_mask", "gamma_raw", "beta_0", "beta_1_raw", "prior_scale",
    "q_track", "q_xview", "vis_attn_raw",
)


class ELPWMModel(nn.Module):
    """Entity-Local Latent Predictive World Model for Video Person Re-ID.

    Inputs: `x_aug` `[B, T, 3, H, W]`, optional `x_clean`, `context_mask`/`target_mask` `[B, T, 5]`.
    Outputs: dicts with `f_id`, `f_hat_id`, `logits`, `r_s`, `z8`, `z8_anchor`, `u`, `m_s`,
    `u_hat_wm`, `u_hat_lofo`, `m_hat_xview`, `vis_logits`, `e_tm`, `alpha_tm`, `g_tm`.
    """

    def __init__(
        self, variant: str = "A4_full", num_classes: int = 625, stride: int | None = None,
        ckpt_path: str | None = None, anchor_layer: int = 8, g_min: float = 0.5,
        r_min: float = 0.5, pool_mode: str = "mean", salience_mode: str = "linear",
        per_part_heads: bool = False, local_branch: bool = False,
        local_patch_shift: bool = False, surprise_mode: str = "cosine",
        use_visibility_head: bool = False, temporal_refiner: bool = False,
        temporal_dim: int = 256, temporal_heads: int = 4, use_xview_wm: bool = False,
        embed_dim: int = 768, depth: int = 12,
        num_heads: int = 12, pred_dim: int = 384, pred_depth: int = 4, pred_heads: int = 6,
        part_dim: int = 256, img_size: tuple[int, int] = (256, 128), drop_path_rate: float = 0.0,
    ) -> None:
        super().__init__()
        if variant not in VARIANT_SPECS:
            raise ValueError(f"Unknown variant {variant!r}; expected one of {tuple(VARIANT_SPECS)}.")
        self.variant = variant
        self.spec = VARIANT_SPECS[variant]
        self.stride = (16 if variant == "S1" else 12) if stride is None else int(stride)
        self.num_parts = 4
        self.depth = int(depth)
        self.use_xview_wm = bool(use_xview_wm)

        self.backbone = ViTBackbone(
            img_size=img_size, patch_size=16, stride=self.stride, embed_dim=embed_dim,
            depth=depth, num_heads=num_heads, anchor_layer=anchor_layer, drop_path_rate=drop_path_rate,
        )
        if ckpt_path is not None:
            self.backbone.load_pretrained(ckpt_path)

        # Keep anchor outside self._modules so parameters()/state_dict() stay clean.
        self._anchor_holder: list[TruncatedFrozenAnchor | None] = [None]
        if self.spec.use_anchor:
            anchor = TruncatedFrozenAnchor(
                img_size=img_size, patch_size=16, stride=self.stride,
                embed_dim=embed_dim, anchor_layer=anchor_layer, num_heads=num_heads,
            )
            if ckpt_path is not None:
                anchor.load_pretrained(ckpt_path)
            else:
                anchor.copy_from_backbone(self.backbone)
            self._anchor_holder[0] = anchor

        if self.spec.head_mode == "part":
            self.local_branch: LocalPartBranch | None = (
                LocalPartBranch(embed_dim, num_heads, stride=self.stride, num_parts=self.num_parts,
                                drop_path=drop_path_rate, patch_shift=local_patch_shift)
                if local_branch else None
            )
            if self.local_branch is not None:
                self.local_branch.init_from_backbone(self.backbone)
            self.tokenizer: EntityPartTokenizer | None = EntityPartTokenizer(
                embed_dim=embed_dim, stride=self.stride, num_parts=self.num_parts, pool_mode=pool_mode,
            )
            self.voe_agg: VoESurpriseAggregator | None = VoESurpriseAggregator(
                embed_dim=embed_dim, num_parts=self.num_parts, use_voe_attn=self.spec.use_voe_attn,
                use_latent_completion=self.spec.use_latent_completion, g_min=g_min, r_min=r_min,
                salience_mode=salience_mode, surprise_mode=surprise_mode,
                use_visibility_head=use_visibility_head, temporal_refiner=temporal_refiner,
                temporal_dim=temporal_dim, temporal_heads=temporal_heads,
            )
        else:
            self.local_branch, self.tokenizer, self.voe_agg = None, None, None

        self.predictor: LatentPredictor | None = (
            LatentPredictor(embed_dim, pred_dim, pred_depth, pred_heads, num_tokens_per_frame=1 + self.num_parts)
            if self.spec.use_predictor else None
        )
        self.head = SeparatedBNNeckHead(
            embed_dim=embed_dim, part_dim=part_dim, num_parts=self.num_parts,
            num_classes=num_classes, mode=self.spec.head_mode,
            per_part_heads=per_part_heads,
        )

    @property
    def anchor(self) -> TruncatedFrozenAnchor | None:
        return self._anchor_holder[0]

    def drop_anchor(self) -> None:
        self._anchor_holder[0] = None

    def to(self, *args: Any, **kwargs: Any) -> ELPWMModel:
        out = super().to(*args, **kwargs)
        if self._anchor_holder[0] is not None:
            self._anchor_holder[0].to_anchor_device(self.backbone.pos_embed.device)
        return out

    def _param_lr(self, name: str, backbone_lr: float, head_lr: float, layer_decay: float) -> float:
        if not (name.startswith("backbone.") or name.startswith("local_branch.")):
            return head_lr
        if layer_decay == 1.0:
            return backbone_lr
        if name.startswith("backbone.patch_embed.") or name in ("backbone.cls_token", "backbone.pos_embed"):
            return backbone_lr * (layer_decay ** self.depth)
        if name.startswith("backbone.blocks."):
            parts = name.split(".")
            if len(parts) > 2 and parts[2].isdigit():
                return backbone_lr * (layer_decay ** (self.depth - 1 - int(parts[2])))
        return backbone_lr

    def trainable_param_groups(
        self, backbone_lr: float = 1e-4, head_lr: float = 2.5e-4,
        weight_decay: float = 5e-4, layer_decay: float = 1.0,
    ) -> list[dict[str, Any]]:
        """Partition trainable parameters into layer-decayed backbone/head and decay/no-decay groups."""
        if not (0.0 < layer_decay <= 1.0):
            raise ValueError(f"layer_decay must be in (0, 1], got {layer_decay}.")
        buckets: dict[tuple[float, float], list[nn.Parameter]] = {}
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            lr = self._param_lr(name, backbone_lr, head_lr, layer_decay)
            wd = 0.0 if (param.ndim < 2 or any(t in name for t in _NO_DECAY_TOKENS)) else weight_decay
            buckets.setdefault((lr, wd), []).append(param)
        return [{"params": params, "lr": lr, "weight_decay": wd} for (lr, wd), params in buckets.items() if params]

    def encode_frame_tokens(self, x: Tensor) -> dict[str, Tensor]:
        """Run backbone (and optional local branch) + part tokenizer without temporal aggregation."""
        assert self.tokenizer is not None
        bb_out = self.backbone(x)
        if self.local_branch is not None:
            lb_out = self.local_branch(bb_out["pre_last"], self.backbone.grid_size)
            u = self.tokenizer(bb_out["cls"], lb_out["local_patch_grid"], local_part_cls=lb_out["local_part_cls"])
        else:
            u = self.tokenizer(bb_out["cls"], bb_out["patch_grid"])
        return {"u": u, "z8": bb_out["z8"], "cls": bb_out["cls"]}

    def _run_part_aggregation(
        self, u: Tensor, voe_gamma_enabled: bool
    ) -> tuple[Tensor | None, dict[str, Tensor], dict[str, Tensor]]:
        assert self.voe_agg is not None
        u_for_agg = (
            self.predictor.forward_temporal_baseline(u)
            if (self.spec.use_temporal_baseline and self.predictor is not None)
            else u
        )
        if self.spec.use_voe_attn and self.predictor is not None and u.shape[1] >= 2:
            with torch.no_grad():
                u_hat_lofo: Tensor | None = self.predictor.forward_lofo(u)
        else:
            u_hat_lofo = None
        voe_out = self.voe_agg(u_for_agg, u_hat_lofo=u_hat_lofo, voe_gamma_enabled=voe_gamma_enabled)
        return u_hat_lofo, voe_out, self.head(voe_out["m_s"])

    def forward_train(
        self, x_aug: Tensor, x_clean: Tensor | None = None, context_mask: Tensor | None = None,
        target_mask: Tensor | None = None, voe_gamma_enabled: bool = True,
    ) -> dict[str, Any]:
        z8_anchor: Tensor | None = None
        if self.anchor is not None and x_clean is not None:
            if self.anchor.pos_embed.device != x_clean.device:
                self.anchor.to_anchor_device(x_clean.device)
            z8_anchor = self.anchor(x_clean)

        if self.spec.head_mode == "global":
            bb_out = self.backbone(x_aug)
            head_out = self.head(bb_out["cls"].mean(dim=1))
            return {
                "f_id": head_out["f_id"], "f_hat_id": head_out["f_hat_id"],
                "logits": head_out["logits"], "part_f_id": None, "part_logits": None,
                "r_s": None, "z8": bb_out["z8"],
                "z8_anchor": z8_anchor, "u": None, "u_hat_wm": None,
                "u_hat_lofo": None, "e_tm": None, "alpha_tm": None, "g_tm": None,
                "m_s": None, "vis_logits": None, "m_hat_xview": None,
            }

        enc_out = self.encode_frame_tokens(x_aug)
        u = enc_out["u"]
        u_hat_lofo, voe_out, head_out = self._run_part_aggregation(u, voe_gamma_enabled)
        u_hat_wm = (
            self.predictor.forward_masked(u, context_mask, target_mask)
            if (self.spec.use_wm and self.predictor is not None and context_mask is not None and target_mask is not None)
            else None
        )
        m_hat_xview = (
            self.predictor.forward_xview(u)
            if (self.use_xview_wm and self.spec.use_wm and self.predictor is not None)
            else None
        )
        return {
            "f_id": head_out["f_id"], "f_hat_id": head_out["f_hat_id"],
            "logits": head_out["logits"], "part_f_id": head_out.get("part_f_id"),
            "part_logits": head_out.get("part_logits"),
            "r_s": voe_out["r_s"], "z8": enc_out["z8"],
            "z8_anchor": z8_anchor, "u": u, "u_hat_wm": u_hat_wm,
            "u_hat_lofo": u_hat_lofo, "e_tm": voe_out["e_tm"],
            "alpha_tm": voe_out["alpha_tm"], "g_tm": voe_out["g_tm"],
            "m_s": voe_out["m_s"], "vis_logits": voe_out.get("vis_logits"),
            "m_hat_xview": m_hat_xview,
        }

    def forward_clip_eval(self, x: Tensor) -> dict[str, Any]:
        bsz, seq_len = x.shape[:2]
        if self.spec.head_mode == "global":
            bb_out = self.backbone(x)
            head_out = self.head(bb_out["cls"].mean(dim=1))
            return {
                "f_hat_id": head_out["f_hat_id"],
                "r_s": torch.ones((bsz, self.num_parts), device=x.device, dtype=torch.float32),
                "e_tm": torch.zeros((bsz, seq_len, 1), device=x.device, dtype=torch.float32),
                "alpha_tm": torch.full((bsz, seq_len, 1), 1.0 / seq_len, device=x.device, dtype=torch.float32),
                "g_tm": torch.ones((bsz, seq_len, 1), device=x.device, dtype=torch.float32),
                "z8": bb_out["z8"],
            }
        enc_out = self.encode_frame_tokens(x)
        _, voe_out, head_out = self._run_part_aggregation(enc_out["u"], voe_gamma_enabled=True)
        return {
            "f_hat_id": head_out["f_hat_id"], "r_s": voe_out["r_s"],
            "e_tm": voe_out["e_tm"], "alpha_tm": voe_out["alpha_tm"],
            "g_tm": voe_out["g_tm"], "z8": enc_out["z8"],
        }

    def extract_tracklet(
        self, x: Tensor, t_chunk: int = 8, eval_mode: str = "chunked", flip_tta: bool = False,
    ) -> dict[str, Tensor]:
        """Extract tracklet descriptor across `T=1`, `2<=T<=t_chunk`, and `T>t_chunk`."""
        return extract_tracklet_features(self, x, t_chunk=t_chunk, eval_mode=eval_mode, flip_tta=flip_tta)


def build_model(cfg: Any = None, **kwargs: Any) -> ELPWMModel:
    """Construct `ELPWMModel` from a config object/dict and/or keyword overrides."""
    params: dict[str, Any] = {}
    if cfg is not None:
        source = getattr(cfg, "model", cfg)
        if is_dataclass(source) and not isinstance(source, type):
            params.update(asdict(source))
        elif isinstance(source, dict):
            params.update(source)
        else:
            params.update(vars(source))
    params.update(kwargs)
    valid_keys = set(inspect.signature(ELPWMModel.__init__).parameters) - {"self"}
    return ELPWMModel(**{k: v for k, v in params.items() if k in valid_keys})
