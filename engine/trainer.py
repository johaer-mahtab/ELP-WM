"""Training loop, optimizer/scheduler setup, AMP, and checkpoint resume for ELP-WM.

Inputs: `ExperimentConfig`, `ELPWMModel`, optional `TruncatedFrozenAnchor`,
`ELPWMCompositeLoss`, and a `PK-T` DataLoader.
Outputs: Checkpoints (`last_checkpoint.pt`, `best_checkpoint.pt`), progress logs, and JSONL metrics.
Pipeline role: AdamW + AMP training with warmup + cosine decay, grad clipping, and schedules.
"""

from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Any, Callable

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from src.datasets import apply_batch_copypaste_occlusion
from src.engine.config import ExperimentConfig
from src.engine.ema import ModelEMA
from src.engine.repro import RunLogger, load_checkpoint, resolve_amp_dtype, save_checkpoint
from src.losses import ELPWMCompositeLoss, is_voe_gamma_active


def build_lr_scheduler(
    optimizer: torch.optim.Optimizer, total_epochs: int, warmup_epochs: int = 5, min_lr_ratio: float = 0.01,
) -> LambdaLR:
    """Create a 5-epoch linear warmup + cosine decay epoch LR scheduler."""
    total_epochs, warmup_epochs, min_ratio = max(1, int(total_epochs)), max(0, int(warmup_epochs)), float(min_lr_ratio)

    def lr_lambda(zero_based_epoch: int) -> float:
        if warmup_epochs > 0 and zero_based_epoch < warmup_epochs:
            return float(zero_based_epoch + 1) / float(warmup_epochs)
        decay_epochs = max(1, total_epochs - warmup_epochs)
        progress = min(1.0, float(zero_based_epoch - warmup_epochs + 1) / float(decay_epochs))
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return LambdaLR(optimizer, lr_lambda=lr_lambda)


def _extract_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Transfer tensor fields in `batch` onto `device`."""
    if not isinstance(batch, dict):
        raise TypeError(f"Expected dict batch from DataLoader, got {type(batch)!r}.")
    return {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


def _anchor_forward(anchor: nn.Module, x_clean: torch.Tensor) -> torch.Tensor:
    """Run frozen anchor in no_grad using its parameter dtype."""
    anchor_param = next(anchor.parameters(), None)
    target_dtype = anchor_param.dtype if anchor_param is not None else x_clean.dtype
    with torch.no_grad():
        return anchor(x_clean.to(dtype=target_dtype))


def train_one_step(
    model: nn.Module, anchor: nn.Module | None, criterion: nn.Module, optimizer: torch.optim.Optimizer,
    batch: dict[str, Any], epoch: int, device: torch.device, scaler: torch.amp.GradScaler | None = None,
    amp_dtype: torch.dtype = torch.float32, grad_clip: float = 1.0, use_wm_loss: bool = True,
    use_anchor_loss: bool = True, gamma_warmup_epochs: int = 5, copypaste_prob: float = 0.0,
    copypaste_persistent_prob: float = 0.5, stride: int = 12, img_size: tuple[int, int] = (256, 128),
) -> dict[str, float]:
    """Execute one forward, composite loss, backward, and optimizer step."""
    data = _extract_batch(batch, device)
    if copypaste_prob > 0.0:
        data = apply_batch_copypaste_occlusion(
            data, stride=stride, img_size=img_size, p_copypaste=copypaste_prob,
            persistent_prob=copypaste_persistent_prob,
        )
    x_aug = data["x_aug"]
    x_clean = data.get("x_clean", x_aug)
    pids = data["pids"] if "pids" in data else data["pid"]
    amp_enabled = device.type == "cuda" and amp_dtype in (torch.float16, torch.bfloat16)

    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
        model_out = model.forward_train(
            x_aug=x_aug, x_clean=x_clean, context_mask=data.get("context_mask"),
            target_mask=data.get("target_mask"),
            voe_gamma_enabled=is_voe_gamma_active(epoch, gamma_warmup_epochs),
        )
        if use_anchor_loss and anchor is not None and model_out.get("z8_anchor") is None:
            model_out["z8_anchor"] = _anchor_forward(anchor, x_clean)

    loss_dict = criterion(
        model_out, pids,
        m_valid=data.get("m_valid"), patch_valid=data.get("patch_valid"),
        stripe_visible=data.get("stripe_visible"),
        epoch=epoch, use_wm_loss=use_wm_loss, use_anchor_loss=use_anchor_loss,
    )
    total_loss = loss_dict["total"]

    if scaler is not None and scaler.is_enabled():
        scaler.scale(total_loss).backward()
        if grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
    else:
        total_loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

    return {k: float(v.detach().item()) for k, v in loss_dict.items()}


class ELPWMTrainer:
    """End-to-end trainer for ELP-WM ablation variants with AMP and resume."""

    def __init__(
        self, cfg: ExperimentConfig, model: nn.Module,
        anchor: nn.Module | None = None, device: torch.device | None = None, cli_command: str = "",
    ) -> None:
        self.cfg = cfg
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
            torch.set_float32_matmul_precision("high")
        self.amp_dtype, amp_enabled = resolve_amp_dtype(cfg.optim.amp, self.device)
        self.anchor = anchor if anchor is not None else getattr(self.model, "anchor", None)
        if self.anchor is not None:
            if hasattr(self.anchor, "to_anchor_device"):
                self.anchor.to_anchor_device(self.device, dtype=self.amp_dtype if amp_enabled else None)
            else:
                self.anchor = self.anchor.to(self.device)
            self.anchor.eval()
            for p in self.anchor.parameters():
                p.requires_grad_(False)
        self.ema = ModelEMA(self.model, decay=cfg.optim.ema_decay) if cfg.optim.ema_decay > 0.0 else None

        self.scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled and self.amp_dtype == torch.float16)
        param_groups = self.model.trainable_param_groups(
            cfg.optim.backbone_lr, cfg.optim.head_lr, cfg.optim.weight_decay,
            layer_decay=cfg.optim.layer_decay,
        )
        try:
            self.optimizer = AdamW(param_groups, fused=(self.device.type == "cuda"))
        except TypeError:
            self.optimizer = AdamW(param_groups)
        self.scheduler = build_lr_scheduler(
            self.optimizer, total_epochs=cfg.optim.epochs,
            warmup_epochs=cfg.optim.warmup_epochs, min_lr_ratio=cfg.optim.min_lr_ratio,
        )
        self.criterion = ELPWMCompositeLoss(
            embed_dim=cfg.model.embed_dim, ce_epsilon=cfg.loss.label_smoothing, triplet_margin=cfg.loss.triplet_margin,
            soft_margin=cfg.loss.soft_margin, wm_target_weight=cfg.loss.lambda_wm_target,
            wm_warmup_epochs=cfg.loss.wm_warmup_epochs, anchor_weight=cfg.loss.lambda_anc,
            gamma_warmup_epochs=cfg.loss.voe_gamma_warmup_epochs, part_loss_weight=cfg.loss.part_loss_weight,
            metric_loss=cfg.loss.metric_loss, circle_margin=cfg.loss.circle_margin,
            circle_gamma=cfg.loss.circle_gamma, visibility_gated_part_loss=cfg.loss.visibility_gated_part_loss,
            lambda_vis=cfg.loss.lambda_vis, lambda_xview=cfg.loss.lambda_xview,
        ).to(self.device)
        self.use_wm_loss = cfg.loss.lambda_wm_target > 0.0
        self.use_anchor_loss = cfg.loss.lambda_anc > 0.0 and self.anchor is not None
        self.output_dir = Path(cfg.output_dir)
        self.logger = RunLogger(self.output_dir)
        amp_name = str(self.amp_dtype).replace("torch.", "")
        self.logger.log_metadata(cli_command=cli_command, config=cfg, amp_dtype=amp_name, seed=cfg.seed)

    def train_epoch(self, loader: Any, epoch: int) -> dict[str, float]:
        """Run one full epoch over `loader` and return averaged loss metrics."""
        sampler = getattr(loader, "sampler", None)
        if callable(getattr(sampler, "set_epoch", None)):
            sampler.set_epoch(epoch)
        self.model.train()
        totals, steps = {}, 0
        total_steps = len(loader) if hasattr(loader, "__len__") else None
        log_every = max(1, total_steps // 4) if total_steps else 50
        total_epochs = self.cfg.optim.epochs
        data_sec, gpu_sec, t_fetch = 0.0, 0.0, time.perf_counter()
        for batch in loader:
            data_sec += time.perf_counter() - t_fetch
            t_gpu = time.perf_counter()
            step_metrics = train_one_step(
                model=self.model, anchor=self.anchor, criterion=self.criterion, optimizer=self.optimizer,
                batch=batch, epoch=epoch, device=self.device, scaler=self.scaler, amp_dtype=self.amp_dtype,
                grad_clip=self.cfg.optim.grad_clip, use_wm_loss=self.use_wm_loss,
                use_anchor_loss=self.use_anchor_loss, gamma_warmup_epochs=self.cfg.loss.voe_gamma_warmup_epochs,
                copypaste_prob=self.cfg.data.copypaste_prob,
                copypaste_persistent_prob=self.cfg.data.copypaste_persistent_prob,
                stride=self.cfg.model.stride, img_size=(self.cfg.data.image_height, self.cfg.data.image_width),
            )
            if self.ema is not None:
                self.ema.update(self.model)
            gpu_sec += time.perf_counter() - t_gpu
            for k, v in step_metrics.items():
                totals[k] = totals.get(k, 0.0) + v
            steps += 1
            if steps == 1 or steps % log_every == 0 or (total_steps is not None and steps == total_steps):
                extra = "".join(f" {k}={step_metrics[k]:.4f}" for k in ("vis", "xview") if k in step_metrics)
                print(
                    f"[Epoch {epoch:03d}/{total_epochs:03d}] step {steps}/{total_steps or '?'} | "
                    f"total={step_metrics['total']:.4f} id={step_metrics['id']:.4f} "
                    f"wm={step_metrics['wm']:.4f} anc={step_metrics['anchor']:.4f}{extra}",
                    flush=True,
                )
            t_fetch = time.perf_counter()
        if steps == 0:
            return {}
        avg = {k: v / steps for k, v in totals.items()}
        avg["data_sec"], avg["gpu_sec"] = data_sec, gpu_sec
        avg["lr_backbone"] = float(self.optimizer.param_groups[0]["lr"])
        avg["lr_head"] = float(self.optimizer.param_groups[-1]["lr"])
        return avg

    def fit(
        self, train_loader: Any, val_fn: Callable[[nn.Module, int], float | dict[str, Any]] | None = None,
        resume_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """Train across configured epochs with periodic checkpointing and resume."""
        start_epoch, best_metric = 1, -float("inf")
        if resume_path is not None:
            meta = load_checkpoint(
                resume_path, self.model, optimizer=self.optimizer, scheduler=self.scheduler,
                scaler=self.scaler, map_location=self.device, restore_rng=True,
            )
            ema_state = (meta.get("extra") or {}).get("ema")
            if self.ema is not None and ema_state is not None:
                self.ema.load_state_dict(ema_state)
            start_epoch, best_metric = meta["epoch"] + 1, meta["best_metric"]

        total_epochs = self.cfg.optim.epochs
        amp_name = str(self.amp_dtype).replace("torch.", "")
        print(
            f"[Train] variant={self.cfg.model.variant} epochs={start_epoch}..{total_epochs} "
            f"device={self.device} amp={amp_name} eval_interval={self.cfg.optim.eval_interval}",
            flush=True,
        )
        last_metrics: dict[str, float] = {}
        for epoch in range(start_epoch, total_epochs + 1):
            t0 = time.perf_counter()
            last_metrics = self.train_epoch(train_loader, epoch)
            self.scheduler.step()
            elapsed = time.perf_counter() - t0
            self.logger.log_metrics(step=epoch, metrics=last_metrics, split="train")
            voe_state = "on" if is_voe_gamma_active(epoch, self.cfg.loss.voe_gamma_warmup_epochs) else "off"
            extra = "".join(f" {k}={last_metrics[k]:.4f}" for k in ("vis", "xview") if k in last_metrics)
            print(
                f"[Epoch {epoch:03d}/{total_epochs:03d}] done ({elapsed:.1f}s: "
                f"data={last_metrics.get('data_sec', 0.0):.1f}s gpu={last_metrics.get('gpu_sec', 0.0):.1f}s) "
                f"| total={last_metrics.get('total', 0.0):.4f} id={last_metrics.get('id', 0.0):.4f} "
                f"wm={last_metrics.get('wm', 0.0):.4f} anc={last_metrics.get('anchor', 0.0):.4f}{extra} "
                f"lam_wm={last_metrics.get('lambda_wm', 0.0):.3f} voe_gamma={voe_state} lr={last_metrics.get('lr_backbone', 0.0):.2e}",
                flush=True,
            )

            if epoch % self.cfg.optim.checkpoint_interval == 0 or epoch == total_epochs:
                self._save_ckpt("last_checkpoint.pt", epoch, best_metric)
                print(f"[Checkpoint] saved last_checkpoint.pt (epoch {epoch:03d})", flush=True)

            if val_fn is not None and (epoch % self.cfg.optim.eval_interval == 0 or epoch == total_epochs):
                best_metric = self._run_validation(val_fn, epoch, total_epochs, best_metric)

        return {"last_metrics": last_metrics, "best_metric": best_metric}

    def _save_ckpt(self, filename: str, epoch: int, best_metric: float, use_ema_weights: bool = False) -> None:
        ckpt_model = self.ema.module if (use_ema_weights and self.ema is not None) else self.model
        extra = {"ema": self.ema.state_dict()} if self.ema is not None else None
        save_checkpoint(
            self.output_dir / filename, ckpt_model, optimizer=self.optimizer, scheduler=self.scheduler,
            scaler=self.scaler, epoch=epoch, best_metric=best_metric, config=self.cfg, extra=extra,
        )

    def _run_validation(
        self, val_fn: Callable[[nn.Module, int], float | dict[str, Any]],
        epoch: int, total_epochs: int, best_metric: float,
    ) -> float:
        eval_model = self.ema.module if self.ema is not None else self.model
        raw_val = val_fn(eval_model, epoch)
        if isinstance(raw_val, dict):
            val_metrics = {k: float(v) for k, v in raw_val.items() if isinstance(v, (int, float))}
            val_score = float(val_metrics.get("mAP", val_metrics.get("val_score", 0.0)))
        else:
            val_score = float(raw_val)
            val_metrics = {"val_score": val_score}
        self.logger.log_metrics(step=epoch, metrics=val_metrics, split="val")
        is_best = val_score > best_metric
        if is_best:
            best_metric = val_score
            self._save_ckpt("best_checkpoint.pt", epoch, best_metric, use_ema_weights=True)
        if "mAP" in val_metrics:
            vmsg = (
                f"[Val Epoch {epoch:03d}/{total_epochs:03d}] mAP={val_metrics['mAP']:.4f} R1={val_metrics.get('rank1', 0.0):.4f} "
                f"R5={val_metrics.get('rank5', 0.0):.4f} ({val_metrics.get('eval_time_sec', 0.0):.1f}s) | best={best_metric:.4f}"
            )
        else:
            vmsg = f"[Val Epoch {epoch:03d}/{total_epochs:03d}] val_score={val_score:.4f} | best={best_metric:.4f}"
        print(vmsg + (" [NEW BEST]" if is_best else ""), flush=True)
        return best_metric
