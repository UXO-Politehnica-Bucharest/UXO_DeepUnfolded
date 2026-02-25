#!/usr/bin/env python3
"""Run baseline benchmarks for cross-domain UXO retrieval."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uxo_unfolded.baselines import (
    BaselineImageDataset,
    CnnCosineConfig,
    PrototypicalConfig,
    SiameseConfig,
    build_label_mapping,
    evaluate_direct_shape_matching,
    run_cnn_cosine_baseline,
    run_prototypical_baseline,
    run_siamese_baseline,
    subset_dataset,
)
from uxo_unfolded.config import load_config
from uxo_unfolded.data import build_datasets
from uxo_unfolded.utils.io import ensure_dir, save_json
from uxo_unfolded.utils.seed import seed_everything


DEFAULT_METHODS = ["direct_shape", "prototypical", "siamese", "cnn_cosine"]


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Run baseline benchmark suite")
    parser.add_argument("--config", required=True, type=str, help="Path to config yaml")
    parser.add_argument("--run-name", default="baseline_benchmarks", type=str)
    parser.add_argument(
        "--methods",
        default=",".join(DEFAULT_METHODS),
        type=str,
        help="Comma-separated methods: direct_shape,prototypical,siamese,cnn_cosine",
    )

    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--max-val", type=int, default=None)
    parser.add_argument("--max-queries", type=int, default=None)
    parser.add_argument("--max-references", type=int, default=None)

    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--num-workers", type=int, default=0)

    parser.add_argument("--proto-backbone", type=str, default="resnet18")
    parser.add_argument("--proto-embedding-dim", type=int, default=128)
    parser.add_argument("--proto-epochs", type=int, default=30)
    parser.add_argument("--proto-episodes", type=int, default=120)
    parser.add_argument("--proto-way", type=int, default=3)
    parser.add_argument("--proto-support", type=int, default=5)
    parser.add_argument("--proto-query", type=int, default=5)
    parser.add_argument("--proto-reference-shots", type=int, default=5)

    parser.add_argument("--siamese-backbone", type=str, default="resnet50")
    parser.add_argument("--siamese-embedding-dim", type=int, default=128)
    parser.add_argument("--siamese-epochs", type=int, default=30)
    parser.add_argument("--siamese-steps", type=int, default=200)
    parser.add_argument("--siamese-margin", type=float, default=1.0)

    parser.add_argument("--cnn-backbone", type=str, default="resnet50")
    parser.add_argument("--cnn-embedding-dim", type=int, default=256)
    parser.add_argument("--cnn-epochs", type=int, default=30)
    parser.add_argument("--cnn-batch-size", type=int, default=64)

    parser.add_argument("--pretrained", action="store_true", help="Use pretrained torchvision backbones when available")

    return parser.parse_args()


def _resolve_device(device_name: str) -> torch.device:
    """Resolve and return the execution device."""
    if device_name.startswith("cuda") and torch.cuda.is_available():
        return torch.device(device_name)
    return torch.device("cpu")


def _save_direct_shape_examples(result: dict[str, Any], method_dir: Path) -> None:
    """Save top-k retrieval examples from Direct Shape Matching to JSON."""
    ranked = result["ranked_indices"]
    query_ids = result["query_ids"]
    query_labels = result["query_labels"]
    ref_ids = result["reference_ids"]
    ref_labels = result["reference_labels"]

    topk = min(5, ranked.shape[1]) if ranked.size else 0
    rows = []
    for i in range(ranked.shape[0]):
        rows.append(
            {
                "query_id": query_ids[i],
                "query_label": query_labels[i],
                "top_matches": [
                    {
                        "reference_id": ref_ids[j],
                        "reference_label": ref_labels[j],
                    }
                    for j in ranked[i, :topk]
                ],
            }
        )

    save_json(method_dir / "retrieval_examples.json", {"results": rows})


def _clean_result(result: dict[str, Any]) -> dict[str, Any]:
    """Remove large array fields from a result dict for JSON serialisation."""
    cleaned = dict(result)
    for key in ["ranked_indices", "query_labels", "reference_labels", "query_ids", "reference_ids"]:
        cleaned.pop(key, None)
    return cleaned


def main() -> None:
    """Run all selected baseline methods and save aggregated results."""
    args = _parse_args()
    cfg = load_config(args.config)
    seed_everything(cfg.seed)

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    unsupported = sorted(set(methods) - set(DEFAULT_METHODS))
    if unsupported:
        raise ValueError(f"Unsupported methods requested: {unsupported}")

    device = _resolve_device(cfg.device)
    print(f"Using device: {device}")

    raw = build_datasets(cfg.data, seed=cfg.seed)
    field_train = subset_dataset(raw["field_train"], args.max_train, seed=cfg.seed + 11)
    field_val = subset_dataset(raw["field_val"], args.max_val, seed=cfg.seed + 13)
    field_test = subset_dataset(raw["field_test"], args.max_queries, seed=cfg.seed + 17)
    reference = subset_dataset(raw["reference"], args.max_references, seed=cfg.seed + 19)

    run_dir = ensure_dir(Path(cfg.output_dir) / args.run_name)

    results: dict[str, Any] = {}

    if "direct_shape" in methods:
        method_dir = ensure_dir(run_dir / "direct_shape")
        direct_result = evaluate_direct_shape_matching(
            query_dataset=field_test,
            reference_dataset=reference,
            topk=cfg.evaluation.topk,
            n_points=256,
        )
        _save_direct_shape_examples(direct_result, method_dir)
        clean = _clean_result(direct_result)
        results["direct_shape"] = clean
        save_json(method_dir / "metrics.json", clean)

    learned_methods = [m for m in methods if m != "direct_shape"]
    if learned_methods:
        label_mapping = build_label_mapping([field_train, field_val, field_test, reference])

        train_ds = BaselineImageDataset(
            base_dataset=field_train,
            image_size=args.image_size,
            label_to_idx=label_mapping,
            augment=True,
            seed=cfg.seed + 21,
        )
        val_ds = BaselineImageDataset(
            base_dataset=field_val,
            image_size=args.image_size,
            label_to_idx=label_mapping,
            augment=False,
            seed=cfg.seed + 23,
        )
        query_ds = BaselineImageDataset(
            base_dataset=field_test,
            image_size=args.image_size,
            label_to_idx=label_mapping,
            augment=False,
            seed=cfg.seed + 29,
        )
        ref_ds = BaselineImageDataset(
            base_dataset=reference,
            image_size=args.image_size,
            label_to_idx=label_mapping,
            augment=False,
            seed=cfg.seed + 31,
        )

        if "prototypical" in learned_methods:
            proto_cfg = PrototypicalConfig(
                backbone=args.proto_backbone,
                pretrained=args.pretrained,
                image_size=args.image_size,
                embedding_dim=args.proto_embedding_dim,
                epochs=args.proto_epochs,
                episodes_per_epoch=args.proto_episodes,
                val_episodes=max(10, args.proto_episodes // 3),
                n_way=args.proto_way,
                n_support=args.proto_support,
                n_query=args.proto_query,
                prototype_refs_per_class=args.proto_reference_shots,
                batch_size_eval=cfg.training.batch_size,
                learning_rate=cfg.training.learning_rate,
                weight_decay=cfg.training.weight_decay,
                early_stopping_patience=min(cfg.training.early_stopping_patience, 8),
            )
            result = run_prototypical_baseline(
                train_dataset=train_ds,
                val_dataset=val_ds,
                query_dataset=query_ds,
                reference_dataset=ref_ds,
                device=device,
                output_dir=run_dir,
                seed=cfg.seed + 101,
                topk=cfg.evaluation.topk,
                cfg=proto_cfg,
                num_workers=args.num_workers,
            )
            results["prototypical"] = result
            save_json(run_dir / "prototypical" / "metrics.json", result)

        if "siamese" in learned_methods:
            siamese_cfg = SiameseConfig(
                backbone=args.siamese_backbone,
                pretrained=args.pretrained,
                image_size=args.image_size,
                embedding_dim=args.siamese_embedding_dim,
                epochs=args.siamese_epochs,
                steps_per_epoch=args.siamese_steps,
                val_steps=max(20, args.siamese_steps // 3),
                pair_batch_size=max(16, cfg.training.batch_size // 4),
                margin=args.siamese_margin,
                batch_size_eval=cfg.training.batch_size,
                learning_rate=cfg.training.learning_rate,
                weight_decay=cfg.training.weight_decay,
                early_stopping_patience=min(cfg.training.early_stopping_patience, 8),
            )
            result = run_siamese_baseline(
                train_dataset=train_ds,
                val_dataset=val_ds,
                query_dataset=query_ds,
                reference_dataset=ref_ds,
                device=device,
                output_dir=run_dir,
                seed=cfg.seed + 201,
                topk=cfg.evaluation.topk,
                cfg=siamese_cfg,
                num_workers=args.num_workers,
            )
            results["siamese"] = result
            save_json(run_dir / "siamese" / "metrics.json", result)

        if "cnn_cosine" in learned_methods:
            cnn_cfg = CnnCosineConfig(
                backbone=args.cnn_backbone,
                pretrained=args.pretrained,
                image_size=args.image_size,
                embedding_dim=args.cnn_embedding_dim,
                epochs=args.cnn_epochs,
                batch_size=args.cnn_batch_size,
                batch_size_eval=cfg.training.batch_size,
                learning_rate=cfg.training.learning_rate,
                weight_decay=cfg.training.weight_decay,
                early_stopping_patience=min(cfg.training.early_stopping_patience, 8),
            )
            result = run_cnn_cosine_baseline(
                train_dataset=train_ds,
                val_dataset=val_ds,
                query_dataset=query_ds,
                reference_dataset=ref_ds,
                device=device,
                output_dir=run_dir,
                seed=cfg.seed + 301,
                topk=cfg.evaluation.topk,
                cfg=cnn_cfg,
                num_workers=args.num_workers,
            )
            results["cnn_cosine"] = result
            save_json(run_dir / "cnn_cosine" / "metrics.json", result)

    summary_table = {}
    for method, payload in results.items():
        metrics = payload.get("metrics", {})
        summary_table[method] = {
            key: float(metrics[key])
            for key in ["R@1", "R@3", "R@5", "MRR", "NDCG@10", "DSS"]
            if key in metrics
        }

    output = {
        "run_dir": str(run_dir),
        "methods": methods,
        "results": results,
        "summary": summary_table,
    }

    save_json(run_dir / "benchmark_results.json", output)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
