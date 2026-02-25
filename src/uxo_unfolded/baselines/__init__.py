"""Baseline methods for benchmark comparisons."""

from .cnn_cosine import CnnCosineConfig, run_cnn_cosine_baseline
from .common import BaselineImageDataset, build_label_mapping, subset_dataset
from .direct_shape import evaluate_direct_shape_matching, prepare_shape_set, rank_single_query_shape
from .prototypical import PrototypicalConfig, run_prototypical_baseline
from .siamese import SiameseConfig, run_siamese_baseline

__all__ = [
    "BaselineImageDataset",
    "CnnCosineConfig",
    "PrototypicalConfig",
    "SiameseConfig",
    "build_label_mapping",
    "evaluate_direct_shape_matching",
    "prepare_shape_set",
    "rank_single_query_shape",
    "run_cnn_cosine_baseline",
    "run_prototypical_baseline",
    "run_siamese_baseline",
    "subset_dataset",
]
