"""Training, evaluation, reproducibility, and stress-testing engine for ELP-WM.

Pipeline role:
    Exports configuration management, reproducibility/checkpoint helpers,
    `ELPWMTrainer`, benchmark evaluation routines, and PersistBench stress tests.
"""

from src.engine.config import (
    DataConfig,
    EvalConfig,
    ExperimentConfig,
    LossConfig,
    ModelConfig,
    OptimConfig,
    VALID_VARIANTS,
    get_ablation_preset,
    load_config,
    save_config,
)
from src.engine.evaluator import (
    compute_anchor_retention,
    evaluate_benchmark,
    evaluate_split,
    extract_dataset_features,
)
from src.engine.repro import (
    RunLogger,
    detect_hardware_info,
    get_git_sha,
    load_checkpoint,
    resolve_amp_dtype,
    save_checkpoint,
    seed_everything,
)
from src.engine.stress_tests import (
    apply_mid_blackout,
    apply_persistent_stripe_occlusion,
    compute_reliability_occlusion_correlation,
    compute_surprise_roc_auc,
    inject_distractor_frames,
    run_stress_suite,
)
from src.engine.trainer import ELPWMTrainer, build_lr_scheduler, train_one_step

__all__ = [
    "DataConfig",
    "ELPWMTrainer",
    "EvalConfig",
    "ExperimentConfig",
    "LossConfig",
    "ModelConfig",
    "OptimConfig",
    "RunLogger",
    "VALID_VARIANTS",
    "apply_mid_blackout",
    "apply_persistent_stripe_occlusion",
    "build_lr_scheduler",
    "compute_anchor_retention",
    "compute_reliability_occlusion_correlation",
    "compute_surprise_roc_auc",
    "detect_hardware_info",
    "evaluate_benchmark",
    "evaluate_split",
    "extract_dataset_features",
    "get_ablation_preset",
    "get_git_sha",
    "inject_distractor_frames",
    "load_checkpoint",
    "load_config",
    "resolve_amp_dtype",
    "run_stress_suite",
    "save_checkpoint",
    "save_config",
    "seed_everything",
    "train_one_step",
]
