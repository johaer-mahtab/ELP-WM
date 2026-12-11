"""CLI entrypoint for training ELP-WM variants on MARS or synthetic smoke data.

Inputs:
    - `--config`: Path to YAML config (e.g., `src/configs/a4_full.yaml`).
    - `--resume`: Optional checkpoint path to resume training state/RNG.
    - `--dry-run`: Run a 2-step synthetic CPU/GPU smoke pass without MARS files.
    - Optional `--seed`, `--output-dir`, `--epochs`, `--override key=val`.
Outputs:
    - Checkpoints (`last_checkpoint.pt`, `best_checkpoint.pt`) and JSONL logs
      under `cfg.output_dir`.
Pipeline role:
    Orchestrates `load_config`, `PKTSampler` + `TrackletDataset` +
    `SinglePassClipTransform`, `build_model`, and `ELPWMTrainer`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import random
import sys
import tempfile
from typing import Any

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader
import yaml

from src.datasets import (
    PKTSampler,
    SinglePassClipTransform,
    TrackletDataset,
    TrackletRecord,
    load_ilids_vid_train_split,
    load_mars_dataset,
)
from src.engine.config import ExperimentConfig, load_config, save_config
from src.engine.evaluator import evaluate_split
from src.engine.repro import seed_everything
from src.engine.trainer import ELPWMTrainer, train_one_step
from src.models import build_model


def _parse_override(item: str) -> tuple[str, Any]:
    if "=" not in item:
        raise argparse.ArgumentTypeError(f"Override must be key=value, got {item!r}.")
    key, raw_val = item.split("=", 1)
    return key.strip(), yaml.safe_load(raw_val)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for ELP-WM training."""
    parser = argparse.ArgumentParser(description="Train ELP-WM on MARS.")
    parser.add_argument("--config", type=str, required=True, help="YAML config path.")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint path to resume.")
    parser.add_argument("--init-from", type=str, default=None, help="Pretrained checkpoint for warm start.")
    parser.add_argument("--split-idx", type=int, default=0, help="Split index for multi-split datasets.")
    parser.add_argument("--dry-run", action="store_true", help="Run synthetic smoke test.")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    parser.add_argument("--output-dir", type=str, default=None, help="Override output dir.")
    parser.add_argument("--epochs", type=int, default=None, help="Override total epochs.")
    parser.add_argument("--no-val", action="store_true", help="Disable periodic MARS validation.")
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Dotted key=value overrides (e.g. model.g_min=0.25).",
    )
    return parser.parse_args(argv)


def _make_synthetic_batch(cfg: ExperimentConfig, batch_size: int = 4) -> dict[str, Any]:
    """Generate a valid single-pass synthetic PK-T batch using PIL + SinglePassClipTransform."""
    t_len = cfg.data.t
    h, w = cfg.data.image_height, cfg.data.image_width
    tf = SinglePassClipTransform(
        img_size=(h, w),
        stride=cfg.model.stride,
        asymmetric_color_jitter=cfg.data.asymmetric_jitter,
        seed=cfg.seed,
    )
    rng = np.random.default_rng(cfg.seed)
    items: list[dict[str, Any]] = []
    for idx in range(batch_size):
        frames = [
            Image.fromarray(rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8))
            for _ in range(t_len)
        ]
        sample = tf(frames)
        sample["pid"] = idx // 2
        items.append(sample)

    return {
        "x_clean": torch.stack([it["x_clean"] for it in items], dim=0),
        "x_aug": torch.stack([it["x_aug"] for it in items], dim=0),
        "context_mask": torch.stack([it["context_mask"] for it in items], dim=0),
        "target_mask": torch.stack([it["target_mask"] for it in items], dim=0),
        "m_valid": torch.stack([it["m_valid"] for it in items], dim=0),
        "patch_valid": torch.stack([it["patch_valid"] for it in items], dim=0),
        "stripe_visible": torch.stack([it["stripe_visible"] for it in items], dim=0),
        "mode_id": torch.tensor([it["mode_id"] for it in items], dtype=torch.long),
        "pids": torch.tensor([it["pid"] for it in items], dtype=torch.long),
    }


class _WorkerSeedInit:
    """Top-level picklable worker init callable for distinct per-worker RNG streams."""

    def __init__(self, base_seed: int) -> None:
        self.base_seed = int(base_seed)

    def __call__(self, worker_id: int) -> None:
        worker_seed = self.base_seed + int(worker_id) * 1009
        random.seed(worker_seed)
        np.random.seed(worker_seed % (2**32))
        torch.manual_seed(worker_seed)
        info = torch.utils.data.get_worker_info()
        if info is not None:
            if hasattr(info.dataset, "rng"):
                info.dataset.rng = random.Random(worker_seed)
            if hasattr(info.dataset, "transform") and hasattr(info.dataset.transform, "rng"):
                info.dataset.transform.rng = random.Random(worker_seed + 17)


def _build_train_loader(
    cfg: ExperimentConfig, split_idx: int = 0
) -> tuple[DataLoader, int, list[TrackletRecord], list[TrackletRecord]]:
    """Load training tracklets, val splits, and construct PK-T DataLoader."""
    ds_name = cfg.data.dataset.strip().lower().replace("-", "_")
    if ds_name == "mars":
        loaded = load_mars_dataset(cfg.data.data_root)
    elif ds_name == "ilids_vid":
        loaded = load_ilids_vid_train_split(cfg.data.data_root, split_idx=split_idx, seed=cfg.seed)
    else:
        raise ValueError(f"Unsupported training dataset {cfg.data.dataset!r}; expected 'mars' or 'ilids_vid'.")
    train_records = loaded["train"]
    if not train_records:
        raise RuntimeError(f"No {ds_name} training tracklets found under {cfg.data.data_root!r}.")
    num_classes = int(loaded["num_train_pids"]) or cfg.model.num_classes
    tf = SinglePassClipTransform(
        img_size=(cfg.data.image_height, cfg.data.image_width),
        stride=cfg.model.stride,
        mode_probs=tuple(cfg.data.mask_probs),  # type: ignore[arg-type]
        asymmetric_color_jitter=cfg.data.asymmetric_jitter,
        color_jitter_hue=cfg.data.color_jitter_hue,
        seed=cfg.seed,
    )
    dataset = TrackletDataset(
        records=train_records,
        seq_len=cfg.data.t,
        transform=tf,
        training=True,
        seed=cfg.seed,
    )
    sampler = PKTSampler(
        dataset,
        p_identities=cfg.data.p,
        k_clips=cfg.data.k,
        camera_balanced=cfg.data.camera_balanced,
        repeats=cfg.data.repeats,
        seed=cfg.seed,
    )
    loader = DataLoader(
        dataset,
        batch_size=cfg.data.p * cfg.data.k,
        sampler=sampler,
        num_workers=cfg.data.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
        persistent_workers=cfg.data.num_workers > 0,
        prefetch_factor=2 if cfg.data.num_workers > 0 else None,
        worker_init_fn=_WorkerSeedInit(cfg.seed),
    )
    return loader, num_classes, loaded["query"], loaded["gallery"]


def _load_warm_start(model: torch.nn.Module, ckpt_path: str) -> None:
    """Load shape-matching weights from a pretrained ELP-WM checkpoint (e.g. MARS -> iLIDS)."""
    payload = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    src_sd = payload.get("model", payload)
    dst_sd = model.state_dict()
    matched = {k: v for k, v in src_sd.items() if k in dst_sd and dst_sd[k].shape == v.shape}
    model.load_state_dict(matched, strict=False)
    if getattr(model, "local_branch", None) is not None and not any(k.startswith("local_branch.") for k in matched):
        model.local_branch.init_from_backbone(model.backbone)
    print(f"[init-from] loaded {len(matched)}/{len(dst_sd)} tensors from {ckpt_path}", flush=True)


def main(argv: list[str] | None = None) -> None:
    """Entrypoint for training or synthetic dry-run verification."""
    args = parse_args(argv)
    overrides: dict[str, Any] = dict(_parse_override(item) for item in args.override)
    if args.seed is not None:
        overrides["seed"] = args.seed
    if args.output_dir is not None:
        overrides["output_dir"] = args.output_dir
    if args.epochs is not None:
        overrides["optim.epochs"] = args.epochs

    cfg = load_config(args.config, overrides=overrides)
    seed_everything(cfg.seed)
    cli_cmd = " ".join(sys.argv)

    if cfg.model.ckpt_path and not Path(cfg.model.ckpt_path).is_file():
        if not args.dry_run:
            raise FileNotFoundError(f"Backbone checkpoint not found: {cfg.model.ckpt_path}")
        cfg.model.ckpt_path = None

    if args.dry_run:
        cfg.model.num_classes = min(cfg.model.num_classes, 8)
        with tempfile.TemporaryDirectory() as tmpdir:
            if args.output_dir is None:
                cfg.output_dir = tmpdir
            model = build_model(cfg)
            trainer = ELPWMTrainer(cfg=cfg, model=model, cli_command=cli_cmd)
            save_config(cfg, Path(cfg.output_dir) / "resolved_config.yaml")
            batch = _make_synthetic_batch(cfg, batch_size=4)
            metrics = train_one_step(
                model=trainer.model,
                anchor=trainer.anchor,
                criterion=trainer.criterion,
                optimizer=trainer.optimizer,
                batch=batch,
                epoch=1,
                device=trainer.device,
                scaler=trainer.scaler,
                amp_dtype=trainer.amp_dtype,
                grad_clip=cfg.optim.grad_clip,
                use_wm_loss=trainer.use_wm_loss,
                use_anchor_loss=trainer.use_anchor_loss,
                gamma_warmup_epochs=cfg.loss.voe_gamma_warmup_epochs,
                copypaste_prob=cfg.data.copypaste_prob,
                copypaste_persistent_prob=cfg.data.copypaste_persistent_prob,
                stride=cfg.model.stride,
                img_size=(cfg.data.image_height, cfg.data.image_width),
            )
            trainer.logger.log_metrics(step=1, metrics=metrics, split="dry_run")
            print(f"[dry-run] variant={cfg.model.variant} metrics={metrics}")
        return

    train_loader, num_classes, query_records, gallery_records = _build_train_loader(
        cfg, split_idx=args.split_idx
    )
    cfg.model.num_classes = num_classes
    model = build_model(cfg)
    if args.init_from and args.resume is None:
        _load_warm_start(model, args.init_from)
        if model.anchor is not None:
            model.anchor.copy_from_backbone(model.backbone)
    trainer = ELPWMTrainer(cfg=cfg, model=model, cli_command=cli_cmd)
    save_config(cfg, Path(cfg.output_dir) / "resolved_config.yaml")

    val_fn = None
    if not args.no_val and query_records and gallery_records:
        def val_fn(eval_model: torch.nn.Module, _epoch: int) -> dict[str, Any]:
            return evaluate_split(
                model=eval_model,
                query_records=query_records,
                gallery_records=gallery_records,
                device=trainer.device,
                t_chunk=cfg.eval.t_chunk,
                eval_mode=cfg.eval.eval_mode,
                t_eval=cfg.eval.t_eval,
                batch_size=cfg.eval.batch_size,
                num_workers=cfg.data.num_workers,
                flip_tta=cfg.eval.flip_tta,
            )

    summary = trainer.fit(train_loader, val_fn=val_fn, resume_path=args.resume)
    print(f"[train] finished best_mAP={summary['best_metric']:.4f}", flush=True)


if __name__ == "__main__":
    main()
