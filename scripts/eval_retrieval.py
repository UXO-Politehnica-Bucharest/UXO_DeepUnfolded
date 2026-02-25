#!/usr/bin/env python3
"""Evaluate retrieval metrics for a trained unfolded model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uxo_unfolded.config import load_config
from uxo_unfolded.data import build_datasets
from uxo_unfolded.evaluation import (
    ThetaStats,
    domain_separation_score,
    encode_dataset,
    load_checkpoint_model,
    rank_queries,
    standardize,
    summarize_retrieval_metrics,
)
from uxo_unfolded.utils.io import save_json
from uxo_unfolded.utils.seed import seed_everything


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Evaluate cross-domain retrieval")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to best checkpoint (.pt)")
    parser.add_argument(
        "--theta-stats",
        type=str,
        default=None,
        help="Path to theta_stats.npz (defaults to checkpoint run dir)",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Optional output path for metrics JSON",
    )
    return parser.parse_args()


def main() -> None:
    """Evaluate cross-domain retrieval metrics on the test split."""
    args = _parse_args()
    cfg = load_config(args.config)
    seed_everything(cfg.seed)

    device = torch.device("cuda" if cfg.device.startswith("cuda") and torch.cuda.is_available() else "cpu")

    ckpt, model = load_checkpoint_model(args.checkpoint, device=device)
    mean_ld = float(ckpt.get("mean_length_diameter", 2.5))

    stats_path = Path(args.theta_stats) if args.theta_stats else Path(args.checkpoint).resolve().parent.parent / "theta_stats.npz"
    if not stats_path.exists():
        raise FileNotFoundError(f"theta stats not found: {stats_path}")

    theta_stats = np.load(stats_path)
    theta_mean = theta_stats["mean"].astype(np.float32)
    theta_std = theta_stats["std"].astype(np.float32)
    stats = ThetaStats(mean=theta_mean, std=theta_std)

    datasets = build_datasets(cfg.data, seed=cfg.seed)
    encoded_query = encode_dataset(
        model,
        datasets["field_test"],
        cfg,
        mean_length_diameter=mean_ld,
        device=device,
    )
    encoded_ref = encode_dataset(
        model,
        datasets["reference"],
        cfg,
        mean_length_diameter=mean_ld,
        device=device,
    )

    query_std = standardize(
        encoded_query.theta,
        stats=stats,
    )
    ref_std = standardize(
        encoded_ref.theta,
        stats=stats,
    )

    ranked_idx, relevance = rank_queries(
        query_theta=query_std,
        ref_theta=ref_std,
        query_labels=encoded_query.labels,
        ref_labels=encoded_ref.labels,
    )

    metrics = summarize_retrieval_metrics(relevance, cfg.evaluation.topk)
    metrics["DSS"] = domain_separation_score(
        field_embeddings=query_std,
        field_labels=encoded_query.labels,
        ref_embeddings=ref_std,
        ref_labels=encoded_ref.labels,
    )

    per_class = {}
    for cls in sorted(set(encoded_query.labels)):
        idx = [i for i, c in enumerate(encoded_query.labels) if c == cls]
        if not idx:
            continue
        rel_cls = relevance[idx]
        per_class[cls] = {
            f"R@{k}": float(np.mean(np.any(rel_cls[:, :k], axis=1))) for k in cfg.evaluation.topk
        }

    result = {
        "num_queries": len(encoded_query.labels),
        "num_references": len(encoded_ref.labels),
        "metrics": metrics,
        "per_class": per_class,
    }

    if args.output_json:
        save_json(args.output_json, result)
    else:
        default_out = Path(args.checkpoint).resolve().parent.parent / "test_metrics.json"
        save_json(default_out, result)

    print(json.dumps(result, indent=2))

    topk = min(5, ranked_idx.shape[1])
    retrieval_rows = []
    for i in range(ranked_idx.shape[0]):
        retrieval_rows.append(
            {
                "query_id": encoded_query.sample_ids[i],
                "query_label": encoded_query.labels[i],
                "top_matches": [
                    {
                        "reference_id": encoded_ref.sample_ids[j],
                        "reference_label": encoded_ref.labels[j],
                    }
                    for j in ranked_idx[i, :topk]
                ],
            }
        )

    out_rank = Path(args.checkpoint).resolve().parent.parent / "retrieval_examples.json"
    save_json(out_rank, {"results": retrieval_rows})


if __name__ == "__main__":
    main()
