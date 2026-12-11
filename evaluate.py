"""CLI entrypoint for evaluating ELP-WM checkpoints on Re-ID benchmarks.

Inputs:
    - `--config`: Path to experiment YAML config.
    - `--checkpoint`: Optional trained `.pt` checkpoint to load.
    - `--benchmark`: Benchmark name (`mars`, `ilids_vid`, `lsvid`, `prid2011`,
      `ccvid`, `mevid`) or `all`.
    - `--data-root`: Dataset root directory (or parent directory when `all`).
    - `--eval-mode`, `--t-chunk`, `--t-eval`, `--output-json`, `--dry-run`.
Outputs:
    - Printed metric summary (mAP, Rank-1/5/10/20, timing) and optional JSON file.
Pipeline role:
    Executes Section 2 evaluation protocol via `evaluate_benchmark` and
    `extract_dataset_features`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import torch

from src.datasets import load_ccvid, load_ilids_vid, load_lsvid, load_mars_dataset, load_mevid, load_prid2011
from src.engine.config import load_config
from src.engine.evaluator import _extract_splits, _normalize_benchmark_name, evaluate_benchmark, evaluate_split
from src.engine.reliability_diag import diagnose_split_reliability
from src.engine.repro import RunLogger, load_checkpoint, seed_everything
from src.models import build_model
from src.retrieval import compute_similarity_matrix, evaluate_reid


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for ELP-WM benchmark evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate ELP-WM on Video Re-ID benchmarks.")
    parser.add_argument("--config", type=str, required=True, help="YAML config path.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Trained checkpoint path.")
    parser.add_argument("--benchmark", type=str, default="mars", help="Benchmark name or 'all'.")
    parser.add_argument("--data-root", type=str, default=None, help="Dataset root path.")
    parser.add_argument("--eval-mode", type=str, default=None, choices=("chunked", "uniform", "strided", "tracklet_global"))
    parser.add_argument("--flip-tta", action="store_true", help="Enable horizontal flip TTA during evaluation.")
    parser.add_argument("--t-chunk", type=int, default=None, help="Chunk size for all-frame eval.")
    parser.add_argument("--t-eval", type=int, default=None, help="Frames for uniform eval.")
    parser.add_argument("--output-json", type=str, default=None, help="Optional JSON output path.")
    parser.add_argument("--split-idx", type=int, default=None, help="Evaluate/diagnose a single split index.")
    parser.add_argument("--diagnose-reliability", action="store_true", help="Run reliability diagnostic on split.")
    parser.add_argument("--dry-run", action="store_true", help="Run synthetic eval smoke test.")
    return parser.parse_args(argv)


def _resolve_data_root(args: argparse.Namespace, cfg: Any, bench: str) -> str:
    root = args.data_root or cfg.data.data_root
    if args.benchmark.lower() == "all" and args.data_root is not None:
        return str(Path(args.data_root) / bench)
    return root


def _load_benchmark_splits(benchmark_name: str, data_root: str) -> tuple[str, list[tuple[Any, Any]]]:
    key = _normalize_benchmark_name(benchmark_name)
    loaders = {
        "mars": load_mars_dataset,
        "ilids_vid": load_ilids_vid,
        "lsvid": load_lsvid,
        "prid2011": load_prid2011,
        "ccvid": load_ccvid,
        "mevid": load_mevid,
    }
    if key not in loaders:
        raise ValueError(f"Unknown benchmark {benchmark_name!r}; expected one of {sorted(loaders)}.")
    return key, _extract_splits(loaders[key](data_root))


def _write_and_print_json(payload: dict[str, Any], output_json: str | None) -> None:
    if output_json:
        out_path = Path(output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


def _run_synthetic_eval(
    model: torch.nn.Module, device: torch.device, t_chunk: int, eval_mode: str, flip_tta: bool = False
) -> dict[str, Any]:
    """Run deterministic synthetic query-gallery matching for smoke verification."""
    model.eval()
    q_clips = torch.randn(4, t_chunk, 3, 256, 128, device=device)
    g_clips = torch.randn(6, t_chunk, 3, 256, 128, device=device)
    with torch.no_grad():
        kw = {"flip_tta": True} if flip_tta else {}
        q_out = model.extract_tracklet(q_clips, t_chunk=t_chunk, eval_mode=eval_mode, **kw)
        g_out = model.extract_tracklet(g_clips, t_chunk=t_chunk, eval_mode=eval_mode, **kw)
    head = getattr(model, "head", None)
    sim = compute_similarity_matrix(
        q_out["f_hat_id"].cpu(),
        g_out["f_hat_id"].cpu(),
        q_rel=q_out["r_s"].cpu() if q_out.get("r_s") is not None else None,
        g_rel=g_out["r_s"].cpu() if g_out.get("r_s") is not None else None,
        global_dim=int(getattr(head, "embed_dim", 768)),
        part_dim=int(getattr(head, "part_dim", 256)),
        num_parts=int(getattr(head, "num_parts", 4)),
    )
    q_pids = torch.tensor([1, 2, 3, 4])
    q_cams = torch.tensor([0, 0, 0, 0])
    g_pids = torch.tensor([1, 2, 3, 4, 0, -1])
    g_cams = torch.tensor([1, 1, 1, 1, 1, 1])
    return evaluate_reid(sim, q_pids, q_cams, g_pids, g_cams)


def _get_split(bench: str, root: str, split_idx: int) -> tuple[str, Any, Any]:
    key, splits = _load_benchmark_splits(bench, root)
    if not (0 <= split_idx < len(splits)):
        raise ValueError(f"split_idx={split_idx} out of range for {key} ({len(splits)} splits).")
    q_recs, g_recs = splits[split_idx]
    return key, q_recs, g_recs


def main(argv: list[str] | None = None) -> None:
    """Entrypoint for benchmark evaluation or synthetic eval dry-run."""
    args = parse_args(argv)
    cfg = load_config(args.config)
    seed_everything(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if (args.checkpoint is not None or args.dry_run) and cfg.model.ckpt_path and not Path(cfg.model.ckpt_path).is_file():
        cfg.model.ckpt_path = None
    if args.dry_run:
        cfg.model.num_classes = min(cfg.model.num_classes, 8)
        cfg.model.ckpt_path = None

    model = build_model(cfg).to(device)
    model.drop_anchor()
    if args.checkpoint is not None:
        load_checkpoint(args.checkpoint, model, map_location=device, restore_rng=False)

    eval_mode = args.eval_mode or cfg.eval.eval_mode
    t_chunk = args.t_chunk or cfg.eval.t_chunk
    t_eval = args.t_eval or cfg.eval.t_eval
    flip_tta = True if args.flip_tta else cfg.eval.flip_tta

    if args.dry_run:
        metrics = _run_synthetic_eval(model, device, t_chunk=t_chunk, eval_mode=eval_mode, flip_tta=flip_tta)
        print(f"[eval dry-run] metrics={metrics}")
        return

    benchmarks = ["mars", "ilids_vid", "lsvid", "prid2011", "ccvid", "mevid"] if args.benchmark.lower() == "all" else [args.benchmark]
    eval_kw = dict(device=device, t_chunk=t_chunk, eval_mode=eval_mode, t_eval=t_eval, batch_size=cfg.eval.batch_size, flip_tta=flip_tta)

    if args.diagnose_reliability:
        diag_results: dict[str, Any] = {}
        idx = 0 if args.split_idx is None else args.split_idx
        for bench in benchmarks:
            key, q_recs, g_recs = _get_split(bench, _resolve_data_root(args, cfg, bench), idx)
            diag_results[bench] = {"benchmark": key, "split_idx": idx, **diagnose_split_reliability(model, q_recs, g_recs, **eval_kw)}
        _write_and_print_json(diag_results, args.output_json)
        return

    results: dict[str, Any] = {}
    for bench in benchmarks:
        root = _resolve_data_root(args, cfg, bench)
        key = _normalize_benchmark_name(bench)
        if args.split_idx is not None and key in ("ilids_vid", "prid2011"):
            _, q_recs, g_recs = _get_split(bench, root, args.split_idx)
            results[bench] = {"benchmark": key, "split_idx": args.split_idx, **evaluate_split(model, q_recs, g_recs, **eval_kw)}
        else:
            results[bench] = evaluate_benchmark(model=model, benchmark_name=bench, data_root=root, **eval_kw)

    logger = RunLogger(cfg.output_dir, filename="eval_metrics.jsonl")
    logger.log_metadata(cli_command=" ".join(sys.argv), config=cfg, amp_dtype="fp32", seed=cfg.seed)
    logger.log_metrics(step=0, metrics=results, split="eval")
    _write_and_print_json(results, args.output_json)


if __name__ == "__main__":
    main()
