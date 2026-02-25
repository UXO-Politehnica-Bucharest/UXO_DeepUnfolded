"""Configuration loading utilities for unfolded UXO retrieval experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class PreprocessConfig:
    isotropy_threshold: float = 1.2
    profile_bins: int = 64
    percentile_low: float = 5.0
    percentile_high: float = 95.0
    min_occupancy: int = 20
    validity_alpha: float = 0.2
    consensus_beta: float = 0.5
    savgol_window: int = 7
    savgol_polyorder: int = 3
    inflection_gamma: float = 0.01
    eps: float = 1e-8
    morphology_closing_radius: int = 3


@dataclass
class AugmentationConfig:
    truncation_min_frac: float = 0.05
    truncation_max_frac: float = 0.25
    morphology_kernels: list[int] = field(default_factory=lambda: [3, 5, 7])
    boundary_noise_sigma: float = 0.02


@dataclass
class SyntheticConfig:
    enabled: bool = False
    image_size: int = 128
    train_per_class: int = 200
    val_per_class: int = 60
    test_per_class: int = 60
    reference_per_class: int = 80


@dataclass
class DataConfig:
    field_train_manifest: str = "data/ctx_train.csv"
    field_val_manifest: str = "data/ctx_val.csv"
    field_test_manifest: str = "data/ctx_test.csv"
    reference_manifest: str = "data/catuxo_reference.csv"
    manifests_root: str = "."
    num_workers: int = 0
    synthetic: SyntheticConfig = field(default_factory=SyntheticConfig)


@dataclass
class ModelConfig:
    profile_bins: int = 64
    fourier_k: int = 8
    embedding_dim: int = 75
    unfold_steps: int = 5
    hidden_dims: list[int] = field(default_factory=lambda: [128, 64, 32])
    spectral_bound: float = 0.95


@dataclass
class TrainingConfig:
    epochs: int = 100
    batch_size: int = 256
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    huber_delta: float = 0.02
    lambda_consistency: float = 0.1
    early_stopping_patience: int = 20
    grad_clip_norm: float = 5.0


@dataclass
class EvaluationConfig:
    topk: list[int] = field(default_factory=lambda: [1, 3, 5])


@dataclass
class ExperimentConfig:
    seed: int = 42
    run_name: str = "unfolded_shape_default"
    output_dir: str = "outputs"
    device: str = "cuda"
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    def to_dict(self) -> dict[str, Any]:
        """Serialise the full config to a nested dictionary."""
        return asdict(self)


def _merge(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge user overrides into the base config dictionary."""
    merged = dict(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _construct(config_dict: dict[str, Any]) -> ExperimentConfig:
    """Instantiate typed config dataclasses from a flat dictionary."""
    preprocess = PreprocessConfig(**config_dict.get("preprocess", {}))
    augmentation = AugmentationConfig(**config_dict.get("augmentation", {}))

    data_cfg = dict(config_dict.get("data", {}))
    synthetic = SyntheticConfig(**data_cfg.pop("synthetic", {}))
    data = DataConfig(**data_cfg, synthetic=synthetic)

    model = ModelConfig(**config_dict.get("model", {}))
    training = TrainingConfig(**config_dict.get("training", {}))
    evaluation = EvaluationConfig(**config_dict.get("evaluation", {}))

    root_kwargs = {
        "seed": config_dict.get("seed", 42),
        "run_name": config_dict.get("run_name", "unfolded_shape_default"),
        "output_dir": config_dict.get("output_dir", "outputs"),
        "device": config_dict.get("device", "cuda"),
    }

    return ExperimentConfig(
        **root_kwargs,
        preprocess=preprocess,
        augmentation=augmentation,
        data=data,
        model=model,
        training=training,
        evaluation=evaluation,
    )


def load_config(path: str | Path) -> ExperimentConfig:
    """Load an experiment YAML and merge it over defaults."""

    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        user_cfg = yaml.safe_load(handle) or {}

    default_cfg = ExperimentConfig().to_dict()
    merged = _merge(default_cfg, user_cfg)
    cfg = _construct(merged)

    if cfg.model.profile_bins != cfg.preprocess.profile_bins:
        raise ValueError(
            "profile_bins must match between model and preprocess sections "
            f"({cfg.model.profile_bins} != {cfg.preprocess.profile_bins})"
        )

    expected_dim = 1 + 1 + cfg.model.profile_bins + 1 + cfg.model.fourier_k
    if cfg.model.embedding_dim != expected_dim:
        raise ValueError(
            "embedding_dim must equal 1 + 1 + N + 1 + K. "
            f"Expected {expected_dim}, got {cfg.model.embedding_dim}"
        )

    return cfg
