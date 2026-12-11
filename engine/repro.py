"""Reproducibility, hardware detection, checkpointing, and JSONL run logging.

Inputs:
    - Integer seeds, model/optimizer/scheduler/scaler states, checkpoint paths,
      and run metadata/metric dictionaries.
Outputs:
    - Deterministic RNG states, git SHA strings, hardware tier descriptions,
      atomic `.pt` checkpoints, and JSONL logs under the run output directory.
Pipeline role:
    Enforces Section 1 of `experimental_plan.md` by recording CLI command, config,
    git commit hash, hardware tier, AMP dtype, seed, and periodic resume state.
"""

from __future__ import annotations

import json
import random
import subprocess
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_git_sha() -> str:
    """Return current HEAD commit SHA, or 'unknown' if git is unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def detect_hardware_info() -> dict[str, Any]:
    """Inspect device availability, GPU tier, and recommended AMP dtype."""
    if not torch.cuda.is_available():
        return {
            "device": "cpu",
            "gpu_name": "CPU",
            "vram_gb": 0.0,
            "tier": "CPU",
            "recommended_amp_dtype": "fp32",
            "bf16_supported": False,
        }
    idx = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(idx)
    name = props.name
    vram_gb = round(props.total_memory / (1024**3), 2)
    bf16_ok = bool(torch.cuda.is_bf16_supported())
    upper = name.upper()
    if "T4" in upper:
        tier = "Colab T4 16GB"
        amp_dtype = "fp16"
    elif "L4" in upper:
        tier = "Colab L4 24GB"
        amp_dtype = "bf16" if bf16_ok else "fp16"
    elif "A100" in upper:
        tier = "Colab A100 40GB"
        amp_dtype = "bf16" if bf16_ok else "fp16"
    else:
        tier = f"GPU ({name}, {vram_gb}GB)"
        amp_dtype = "bf16" if bf16_ok else "fp16"
    return {
        "device": f"cuda:{idx}",
        "gpu_name": name,
        "vram_gb": vram_gb,
        "tier": tier,
        "recommended_amp_dtype": amp_dtype,
        "bf16_supported": bf16_ok,
    }


def resolve_amp_dtype(requested: str, device: torch.device) -> tuple[torch.dtype, bool]:
    """Map requested AMP mode ('auto', 'fp16', 'bf16', 'fp32') to dtype & enabled."""
    if device.type != "cuda":
        return torch.float32, False
    mode = requested.lower()
    if mode == "auto":
        hw = detect_hardware_info()
        mode = hw["recommended_amp_dtype"]
    if mode == "fp16":
        return torch.float16, True
    if mode == "bf16":
        return torch.bfloat16, True
    if mode == "fp32":
        return torch.float32, False
    raise ValueError(f"Unsupported AMP mode: {requested!r}")


def _capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: dict[str, Any] | None) -> None:
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        cpu_state = torch.as_tensor(state["torch_cpu"]).detach().to(device="cpu", dtype=torch.uint8)
        torch.set_rng_state(cpu_state)
    if "torch_cuda" in state and torch.cuda.is_available():
        cuda_states = [
            torch.as_tensor(s).detach().to(device="cpu", dtype=torch.uint8)
            for s in state["torch_cuda"]
        ]
        if len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cuda_states)
        elif cuda_states:
            torch.cuda.set_rng_state(cuda_states[0])


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any = None,
    scaler: Any = None,
    epoch: int = 0,
    best_metric: float = 0.0,
    config: Any = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Save model, optimizer, scheduler, GradScaler, and RNG states to disk."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_payload = asdict(config) if is_dataclass(config) else config
    payload = {
        "epoch": int(epoch),
        "best_metric": float(best_metric),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "rng_state": _capture_rng_state(),
        "config": cfg_payload,
        "extra": extra or {},
    }
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(out_path)
    return out_path


def load_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any = None,
    scaler: Any = None,
    map_location: str | torch.device = "cpu",
    restore_rng: bool = True,
) -> dict[str, Any]:
    """Load checkpoint states into model and optional optimizer/scheduler/scaler."""
    del map_location
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and ckpt.get("optimizer") is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler is not None and ckpt.get("scheduler") is not None:
        scheduler.load_state_dict(ckpt["scheduler"])
    if scaler is not None and ckpt.get("scaler") is not None:
        scaler.load_state_dict(ckpt["scaler"])
    if restore_rng:
        _restore_rng_state(ckpt.get("rng_state"))
    return {
        "epoch": int(ckpt.get("epoch", 0)),
        "best_metric": float(ckpt.get("best_metric", 0.0)),
        "config": ckpt.get("config"),
        "extra": ckpt.get("extra", {}),
    }


class RunLogger:
    """JSONL metrics and run-metadata logger for reproducible experiments."""

    def __init__(self, output_dir: str | Path, filename: str = "metrics.jsonl") -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.output_dir / filename
        self.meta_path = self.output_dir / "run_metadata.json"

    def log_metadata(
        self,
        cli_command: str,
        config: Any,
        amp_dtype: str,
        seed: int,
        extra: dict[str, Any] | None = None,
    ) -> Path:
        """Write run metadata (CLI command, config, git SHA, hardware, AMP, seed)."""
        cfg_payload = asdict(config) if is_dataclass(config) else config
        payload = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "cli_command": cli_command,
            "git_sha": get_git_sha(),
            "hardware": detect_hardware_info(),
            "amp_dtype": amp_dtype,
            "seed": int(seed),
            "config": cfg_payload,
            "extra": extra or {},
        }
        self.meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return self.meta_path

    def log_metrics(
        self, step: int, metrics: dict[str, Any], split: str = "train"
    ) -> None:
        """Append a single structured JSONL metric record."""
        record = {
            "timestamp": time.time(),
            "split": split,
            "step": int(step),
            **metrics,
        }
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
