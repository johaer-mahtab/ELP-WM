"""Configuration dataclasses, ablation presets, and YAML I/O for ELP-WM.

Inputs:
    - YAML configuration file paths and optional dotted-key override dicts.
    - Ablation variant identifiers in {B0, B0_part, B1, A1, A2, A3, A4_attn, A4_full, S1}.
Outputs:
    - Structured `ExperimentConfig` instances and serialized YAML files.
Pipeline role:
    Centralizes all model, dataset, loss, optimization, and evaluation settings
    for training, benchmark evaluation, and PersistBench stress-test runs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

VALID_VARIANTS = (
    "B0",
    "B0_part",
    "B1",
    "A1",
    "A2",
    "A3",
    "A4_attn",
    "A4_full",
    "S1",
)


@dataclass
class ModelConfig:
    """Model architecture and checkpoint parameters for ELP-WM variants."""

    variant: str = "A4_full"
    num_classes: int = 625
    stride: int = 12
    ckpt_path: str | None = "src/backbone/jx_vit_base_p16_224-80ecf9dd.pth"
    anchor_layer: int = 8
    g_min: float = 0.5
    r_min: float = 0.5
    drop_path_rate: float = 0.0
    pool_mode: str = "mean"
    salience_mode: str = "linear"
    per_part_heads: bool = False
    local_branch: bool = False
    local_patch_shift: bool = False
    surprise_mode: str = "cosine"
    use_visibility_head: bool = False
    temporal_refiner: bool = False
    temporal_dim: int = 256
    temporal_heads: int = 4
    use_xview_wm: bool = False
    embed_dim: int = 768
    depth: int = 12
    num_heads: int = 12
    pred_dim: int = 384
    pred_depth: int = 4
    pred_heads: int = 6
    part_dim: int = 256

    def to_model_kwargs(self) -> dict[str, Any]:
        """Return kwargs matching `ELPWMModel` / `build_model` signature."""
        return {
            "variant": self.variant,
            "num_classes": self.num_classes,
            "stride": self.stride,
            "ckpt_path": self.ckpt_path,
            "anchor_layer": self.anchor_layer,
            "g_min": self.g_min,
            "r_min": self.r_min,
            "drop_path_rate": self.drop_path_rate,
            "pool_mode": self.pool_mode,
            "salience_mode": self.salience_mode,
            "per_part_heads": self.per_part_heads,
            "local_branch": self.local_branch,
            "local_patch_shift": self.local_patch_shift,
            "surprise_mode": self.surprise_mode,
            "use_visibility_head": self.use_visibility_head,
            "temporal_refiner": self.temporal_refiner,
            "temporal_dim": self.temporal_dim,
            "temporal_heads": self.temporal_heads,
            "use_xview_wm": self.use_xview_wm,
            "embed_dim": self.embed_dim,
            "depth": self.depth,
            "num_heads": self.num_heads,
            "pred_dim": self.pred_dim,
            "pred_depth": self.pred_depth,
            "pred_heads": self.pred_heads,
            "part_dim": self.part_dim,
        }


@dataclass
class DataConfig:
    """Dataset, PK-T sampling, and single-pass augmentation settings."""

    dataset: str = "mars"
    data_root: str = "data/mars"
    p: int = 8
    k: int = 4
    t: int = 4
    camera_balanced: bool = False
    repeats: int = 1
    color_jitter_hue: float = 0.1
    image_height: int = 256
    image_width: int = 128
    num_workers: int = 4
    asymmetric_jitter: bool = True
    mask_probs: list[float] = field(default_factory=lambda: [0.4, 0.3, 0.3])
    copypaste_prob: float = 0.0
    copypaste_persistent_prob: float = 0.5


@dataclass
class LossConfig:
    """Composite loss weights and warmup schedule parameters."""

    lambda_wm_target: float = 0.25
    wm_warmup_epochs: int = 5
    voe_gamma_warmup_epochs: int = 5
    lambda_anc: float = 0.10
    label_smoothing: float = 0.1
    triplet_margin: float = 0.3
    soft_margin: bool = False
    part_loss_weight: float = 1.0
    metric_loss: str = "triplet"
    circle_margin: float = 0.25
    circle_gamma: float = 32.0
    visibility_gated_part_loss: bool = False
    lambda_vis: float = 0.0
    lambda_xview: float = 0.0


@dataclass
class OptimConfig:
    """Optimizer, LR schedule, AMP precision, and checkpointing settings."""

    epochs: int = 100
    warmup_epochs: int = 5
    backbone_lr: float = 1e-4
    head_lr: float = 2.5e-4
    weight_decay: float = 5e-4
    min_lr_ratio: float = 0.01
    grad_clip: float = 1.0
    amp: str = "auto"
    checkpoint_interval: int = 5
    eval_interval: int = 5
    ema_decay: float = 0.0
    layer_decay: float = 1.0


@dataclass
class EvalConfig:
    """Inference sampling, chunking, and benchmark list configuration."""

    benchmarks: list[str] = field(default_factory=lambda: ["mars"])
    t_eval: int = 8
    t_chunk: int = 8
    eval_mode: str = "chunked"
    flip_tta: bool = False
    batch_size: int = 32


@dataclass
class ExperimentConfig:
    """Top-level configuration container for an ELP-WM run."""

    name: str = "a4_full"
    seed: int = 42
    output_dir: str = "outputs/a4_full"
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)


def get_ablation_preset(variant: str) -> ExperimentConfig:
    """Return a canonical ExperimentConfig for one of the 9 ablation variants."""
    if variant not in VALID_VARIANTS:
        raise ValueError(
            f"Unknown variant {variant!r}; expected one of {VALID_VARIANTS}."
        )
    cfg = ExperimentConfig(name=variant.lower(), output_dir=f"outputs/{variant.lower()}")
    cfg.model.variant = variant

    if variant in ("B0", "B0_part", "B1"):
        cfg.model.g_min = 1.0
        cfg.loss.lambda_wm_target = 0.0
        cfg.loss.lambda_anc = 0.0
        cfg.data.asymmetric_jitter = False
    elif variant == "A1":
        cfg.model.g_min = 1.0
        cfg.loss.lambda_wm_target = 0.0
        cfg.loss.lambda_anc = 0.10
        cfg.data.asymmetric_jitter = False
    elif variant == "A2":
        cfg.model.g_min = 1.0
        cfg.loss.lambda_wm_target = 0.25
        cfg.loss.lambda_anc = 0.10
        cfg.data.asymmetric_jitter = False
    elif variant == "A3":
        cfg.model.g_min = 1.0
        cfg.loss.lambda_wm_target = 0.25
        cfg.loss.lambda_anc = 0.10
        cfg.data.asymmetric_jitter = True
    elif variant == "A4_attn":
        cfg.model.g_min = 1.0
        cfg.loss.lambda_wm_target = 0.25
        cfg.loss.lambda_anc = 0.10
        cfg.data.asymmetric_jitter = True
    elif variant == "A4_full":
        cfg.model.g_min = 0.5
        cfg.loss.lambda_wm_target = 0.25
        cfg.loss.lambda_anc = 0.10
        cfg.data.asymmetric_jitter = True
    elif variant == "S1":
        cfg.model.stride = 16
        cfg.model.g_min = 0.5
        cfg.data.t = 8
        cfg.loss.lambda_wm_target = 0.25
        cfg.loss.lambda_anc = 0.10
        cfg.data.asymmetric_jitter = True
    return cfg


def _merge_dataclass(obj: Any, values: dict[str, Any]) -> Any:
    """Recursively update dataclass fields from a dictionary."""
    for key, val in values.items():
        if not hasattr(obj, key):
            raise KeyError(f"Unknown config field {key!r} on {type(obj).__name__}.")
        current = getattr(obj, key)
        if hasattr(current, "__dataclass_fields__") and isinstance(val, dict):
            _merge_dataclass(current, val)
        else:
            setattr(obj, key, val)
    return obj


def _apply_override(cfg: ExperimentConfig, dotted_key: str, value: Any) -> None:
    """Set a dotted config attribute such as `optim.epochs`."""
    parts = dotted_key.split(".")
    target: Any = cfg
    for part in parts[:-1]:
        if not hasattr(target, part):
            raise KeyError(f"Unknown config section {part!r} in {dotted_key!r}.")
        target = getattr(target, part)
    leaf = parts[-1]
    if not hasattr(target, leaf):
        raise KeyError(f"Unknown config field {leaf!r} in {dotted_key!r}.")
    setattr(target, leaf, value)


def load_config(
    path: str | Path, overrides: dict[str, Any] | None = None
) -> ExperimentConfig:
    """Load an ExperimentConfig from YAML, seeded by its variant preset if set."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Config at {path} must deserialize to a mapping.")
    variant = raw.get("model", {}).get("variant", "A4_full")
    cfg = get_ablation_preset(variant)
    _merge_dataclass(cfg, raw)
    if overrides:
        for key, val in overrides.items():
            if "." in key:
                _apply_override(cfg, key, val)
            elif isinstance(val, dict) and hasattr(getattr(cfg, key, None), "__dataclass_fields__"):
                _merge_dataclass(getattr(cfg, key), val)
            else:
                _apply_override(cfg, key, val)
    return cfg


def save_config(cfg: ExperimentConfig, path: str | Path) -> Path:
    """Serialize an ExperimentConfig cleanly to a YAML file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(cfg)
    out_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return out_path
