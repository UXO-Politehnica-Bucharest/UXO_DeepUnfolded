#!/usr/bin/env python3
"""Train the unfolded shape network."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uxo_unfolded.config import ExperimentConfig, load_config
from uxo_unfolded.data import build_datasets, make_loader
from uxo_unfolded.evaluation import (
    compute_theta_stats,
    encode_dataset,
    rank_queries,
    standardize,
    summarize_retrieval_metrics,
)
from uxo_unfolded.training import build_model, compute_dataset_statistics, train_model
from uxo_unfolded.utils.io import ensure_dir, load_torch_checkpoint, save_json
from uxo_unfolded.utils.seed import seed_everything


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Train deep unfolded UXO retrieval model")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Optional override for cfg.run_name",
    )
    return parser.parse_args()


def _resolve_device(cfg: ExperimentConfig) -> torch.device:
    """Resolve and return the execution device."""
    if cfg.device.startswith("cuda") and torch.cuda.is_available():
        return torch.device(cfg.device)
    return torch.device("cpu")


def main() -> None:
    """Train the unfolded shape network and save checkpoints."""
    args = _parse_args()
    cfg = load_config(args.config)
    if args.run_name:
        cfg.run_name = args.run_name

    seed_everything(cfg.seed)
    device = _resolve_device(cfg)
    print(f"Using device: {device}")

    datasets = build_datasets(cfg.data, seed=cfg.seed)
    train_loader = make_loader(
        datasets["field_train"],
        batch_size=cfg.training.batch_size,
        shuffle=True,
        num_workers=cfg.data.num_workers,
        seed=cfg.seed,
    )
    val_loader = make_loader(
        datasets["field_val"],
        batch_size=cfg.training.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        seed=cfg.seed + 1,
    )

    stats = compute_dataset_statistics(datasets["field_train"], cfg)
    model = build_model(cfg, stats, device=device)

    outputs = train_model(
        cfg=cfg,
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        stats=stats,
        device=device,
    )

    ckpt = load_torch_checkpoint(outputs.best_checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    encoded_train = encode_dataset(
        model,
        datasets["field_train"],
        cfg,
        mean_length_diameter=stats.mean_length_diameter,
        device=device,
    )
    encoded_val = encode_dataset(
        model,
        datasets["field_val"],
        cfg,
        mean_length_diameter=stats.mean_length_diameter,
        device=device,
    )
    encoded_ref = encode_dataset(
        model,
        datasets["reference"],
        cfg,
        mean_length_diameter=stats.mean_length_diameter,
        device=device,
    )

    theta_stats = compute_theta_stats(encoded_train.theta)

    np.savez(
        outputs.run_dir / "theta_stats.npz",
        mean=theta_stats.mean,
        std=theta_stats.std,
    )

    val_query_std = standardize(encoded_val.theta, theta_stats)
    ref_std = standardize(encoded_ref.theta, theta_stats)
    _, relevance = rank_queries(
        query_theta=val_query_std,
        ref_theta=ref_std,
        query_labels=encoded_val.labels,
        ref_labels=encoded_ref.labels,
    )
    metrics = summarize_retrieval_metrics(relevance, cfg.evaluation.topk)

    save_json(outputs.run_dir / "val_metrics.json", metrics)
    save_json(outputs.run_dir / "train_config.json", cfg.to_dict())

    summary = {
        "run_dir": str(outputs.run_dir),
        "best_checkpoint": str(outputs.best_checkpoint),
        "last_checkpoint": str(outputs.last_checkpoint),
        "theta_stats": str(outputs.run_dir / "theta_stats.npz"),
        "val_metrics": metrics,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
