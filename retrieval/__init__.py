"""Similarity matching and Re-ID ranking evaluation utilities for ELP-WM.

Pipeline role:
    Exports block-normalized pairwise reliability similarity scoring and
    standard gallery-filtered mAP/CMC ranking & multi-split aggregation.
"""

from src.retrieval.matching import compute_similarity_matrix, split_and_normalize_blocks
from src.retrieval.ranking import aggregate_split_metrics, evaluate_reid

__all__ = [
    "aggregate_split_metrics",
    "compute_similarity_matrix",
    "evaluate_reid",
    "split_and_normalize_blocks",
]
