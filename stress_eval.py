"""CLI entrypoint for PersistBench stress tests and blocks.8 anchor audit.

Inputs:
    - `--config`: Path to experiment YAML config.
    - `--checkpoint`: Optional trained checkpoint to load.
    - `--benchmark`: Target dataset (`mars` or `ilids_vid`) for stress evaluation.
    - `--data-root`: Dataset root directory.
    - `--anchor-check`: Also evaluate Diagnostic Audit 4 (`blocks.8` retention).
    - `--dry-run`: Run Stress Tests 1-3 + anchor check on synthetic clips.
Outputs:
    - JSON summary of blackout retention, disjoint stripe occlusion +
      reliability correlation, distractor ROC-AUC, and anchor cosine retention.
Pipeline role:
    Executes Section 6 diagnostics (`experimental_plan.md`) via
    `run_stress_suite` and `compute_anchor_retention`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
from typing import Any

import torch
from torch.utils.data import DataLoader

from src.datasets import EvalClipTransform, TrackletDataset, load_ilids_vid, load_mars_dataset
from src.engine.config import load_config
from src.engine.evaluator import compute_anchor_retention
from src.engine.repro import RunLogger, load_checkpoint, seed_everything
from src.engine.stress_tests import run_stress_suite
from src.models import TruncatedFrozenAnchor, build_model


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for PersistBench stress evaluation."""
    parser = argparse.ArgumentParser(description="Run PersistBench stress tests on ELP-WM.")
    parser.add_argument("--config", type=str, required=True, help="YAML config path.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Trained checkpoint path.")
    parser.add_argument("--benchmark", type=str, default="mars", choices=("mars", "ilids_vid"))
    parser.add_argument("--data-root", type=str, default=None, help="Dataset root path.")
    parser.add_argument("--max-clips", type=int, default=64, help="Max query/gallery clips to load.")
    parser.add_argument("--anchor-check", action="store_true", help="Run blocks.8 anchor audit.")
    parser.add_argument("--output-json", type=str, default=None, help="Optional JSON output path.")
    parser.add_argument("--dry-run", action="store_true", help="Run synthetic stress smoke suite.")
    return parser.parse_args(argv)


def _stack_records(records: list[Any], t_len: int, max_clips: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    subset = records[:max_clips]
    ds = TrackletDataset(
        records=subset, seq_len=t_len, transform=EvalClipTransform(), training=False
    )
    frames, pids, camids = [], [], []
    for item in ds:
        frames.append(item["frames"])
        pids.append(item["pid"])
        camids.append(item["camid"])
    return (
        torch.stack(frames, dim=0),
        torch.tensor(pids, dtype=torch.long),
        torch.tensor(camids, dtype=torch.long),
    )


def main(argv: list[str] | None = None) -> None:
    """Entrypoint for stress tests 1-3 and optional blocks.8 anchor retention check."""
    args = parse_args(argv)
    cfg = load_config(args.config)
    seed_everything(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.dry_run:
        cfg.model.num_classes = min(cfg.model.num_classes, 8)
        cfg.model.ckpt_path = None
    elif cfg.model.ckpt_path and not Path(cfg.model.ckpt_path).is_file():
        cfg.model.ckpt_path = None

    model = build_model(cfg).to(device)
    if args.checkpoint is not None:
        load_checkpoint(args.checkpoint, model, map_location=device, restore_rng=False)

    t_eval = cfg.eval.t_eval
    if args.dry_run:
        q_frames = torch.randn(4, t_eval, 3, 256, 128)
        g_frames = torch.randn(4, t_eval, 3, 256, 128)
        q_pids = torch.tensor([1, 2, 3, 4])
        q_cams = torch.tensor([0, 0, 0, 0])
        g_pids = torch.tensor([1, 2, 3, 4])
        g_cams = torch.tensor([1, 1, 1, 1])
        dist_frames = torch.randn(6, 3, 256, 128)
    else:
        root = args.data_root or cfg.data.data_root
        if args.benchmark == "mars":
            mars = load_mars_dataset(root)
            q_recs = mars["query"]
            g_recs = [r for r in mars["gallery"] if not r.is_junk and not r.is_distractor]
            d_recs = [r for r in mars["gallery"] if r.is_distractor]
        else:
            splits = load_ilids_vid(root, num_splits=1, seed=cfg.seed)
            q_recs, g_recs = splits[0]
            d_recs = []
        q_frames, q_pids, q_cams = _stack_records(q_recs, t_eval, args.max_clips)
        g_frames, g_pids, g_cams = _stack_records(g_recs, t_eval, args.max_clips)
        dist_frames = (
            _stack_records(d_recs, t_eval, min(16, len(d_recs)))[0] if d_recs else None
        )

    results = run_stress_suite(
        model=model,
        q_frames=q_frames,
        g_frames=g_frames,
        q_pids=q_pids,
        q_camids=q_cams,
        g_pids=g_pids,
        g_camids=g_cams,
        distractor_frames=dist_frames,
        device=device,
        stride=cfg.model.stride,
        t_chunk=cfg.eval.t_chunk,
        eval_mode=cfg.eval.eval_mode,
        seed=cfg.seed,
    )

    if args.anchor_check:
        anchor = model.anchor
        if anchor is None:
            anchor = TruncatedFrozenAnchor(
                stride=cfg.model.stride,
                embed_dim=cfg.model.embed_dim,
                anchor_layer=cfg.model.anchor_layer,
                num_heads=cfg.model.num_heads,
            )
            if cfg.model.ckpt_path:
                anchor.load_pretrained(cfg.model.ckpt_path)
        anchor.to_anchor_device(device)
        loader = DataLoader([{"frames": q_frames}], batch_size=None)
        results["anchor_retention"] = compute_anchor_retention(model, anchor, loader, device)

    if args.dry_run:
        with tempfile.TemporaryDirectory() as tmpdir:
            logger = RunLogger(tmpdir, filename="stress_metrics.jsonl")
            logger.log_metadata(cli_command=" ".join(sys.argv), config=cfg, amp_dtype="fp32", seed=cfg.seed)
            logger.log_metrics(step=0, metrics=results, split="stress")
    else:
        logger = RunLogger(cfg.output_dir, filename="stress_metrics.jsonl")
        logger.log_metadata(cli_command=" ".join(sys.argv), config=cfg, amp_dtype="fp32", seed=cfg.seed)
        logger.log_metrics(step=0, metrics=results, split="stress")

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
