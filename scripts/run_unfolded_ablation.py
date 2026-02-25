#!/usr/bin/env python3
"""Run unfolded-model ablations (depth and feature groups)."""

from __future__ import annotations

import argparse
import csv
import json
import time
from copy import deepcopy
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
    domain_separation_score,
    encode_dataset,
    load_checkpoint_model,
    rank_queries,
    standardize,
    summarize_retrieval_metrics,
)
from uxo_unfolded.training import build_model, compute_dataset_statistics, train_model
from uxo_unfolded.utils.io import ensure_dir, load_torch_checkpoint, save_json
from uxo_unfolded.utils.seed import seed_everything


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Run ablations for unfolded model")
    parser.add_argument("--config", required=True, type=str)
    parser.add_argument("--mode", choices=["depth", "params", "all"], default="all")
    parser.add_argument("--output-dir", default="outputs/ablations", type=str)

    parser.add_argument("--t-values", default="1,2,3,5,8,10", type=str)
    parser.add_argument("--run-prefix", default="ablation_depth", type=str)
    parser.add_argument("--depth-epochs", type=int, default=None)

    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--theta-stats", type=str, default=None)

    return parser.parse_args()


def _resolve_device(cfg: ExperimentConfig) -> torch.device:
    """Resolve and return the execution device."""
    if cfg.device.startswith("cuda") and torch.cuda.is_available():
        return torch.device(cfg.device)
    return torch.device("cpu")


def _evaluate_model(cfg: ExperimentConfig, model, datasets, mean_ld: float, device: torch.device) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Encode test and reference sets, rank queries, and compute retrieval metrics."""
    encoded_train = encode_dataset(model, datasets["field_train"], cfg, mean_ld, device)
    encoded_query = encode_dataset(model, datasets["field_test"], cfg, mean_ld, device)
    encoded_ref = encode_dataset(model, datasets["reference"], cfg, mean_ld, device)

    theta_stats = compute_theta_stats(encoded_train.theta)
    query_std = standardize(encoded_query.theta, theta_stats)
    ref_std = standardize(encoded_ref.theta, theta_stats)

    _, relevance = rank_queries(
        query_theta=query_std,
        ref_theta=ref_std,
        query_labels=encoded_query.labels,
        ref_labels=encoded_ref.labels,
    )
    metrics = summarize_retrieval_metrics(relevance, topk=cfg.evaluation.topk)
    return metrics, query_std, ref_std


def _write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    """Write a list of result dicts to a CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_depth_ablation(base_cfg: ExperimentConfig, args: argparse.Namespace, out_root: Path) -> dict[str, object]:
    """Sweep unfolding depths T=1..max and report retrieval metrics for each."""
    device = _resolve_device(base_cfg)
    t_values = [int(x.strip()) for x in args.t_values.split(",") if x.strip()]

    rows: list[dict[str, object]] = []
    for t in t_values:
        cfg = deepcopy(base_cfg)
        cfg.model.unfold_steps = t
        cfg.run_name = f"{args.run_prefix}_T{t}"
        if args.depth_epochs is not None:
            cfg.training.epochs = int(args.depth_epochs)

        seed_everything(cfg.seed + t)
        datasets = build_datasets(cfg.data, seed=cfg.seed + t)

        train_loader = make_loader(
            datasets["field_train"],
            batch_size=cfg.training.batch_size,
            shuffle=True,
            num_workers=cfg.data.num_workers,
            seed=cfg.seed + 11,
        )
        val_loader = make_loader(
            datasets["field_val"],
            batch_size=cfg.training.batch_size,
            shuffle=False,
            num_workers=cfg.data.num_workers,
            seed=cfg.seed + 13,
        )

        stats = compute_dataset_statistics(datasets["field_train"], cfg)
        model = build_model(cfg, stats, device=device)

        start = time.perf_counter()
        outputs = train_model(
            cfg=cfg,
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            stats=stats,
            device=device,
        )
        elapsed_hours = (time.perf_counter() - start) / 3600.0

        ckpt = load_torch_checkpoint(outputs.best_checkpoint, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        model.eval()

        metrics, _, _ = _evaluate_model(cfg, model, datasets, stats.mean_length_diameter, device)

        row = {
            "T": t,
            "R@1": float(metrics.get("R@1", 0.0)),
            "R@3": float(metrics.get("R@3", 0.0)),
            "R@5": float(metrics.get("R@5", 0.0)),
            "NDCG@10": float(metrics.get("NDCG@10", 0.0)),
            "MRR": float(metrics.get("MRR", 0.0)),
            "training_hours": float(elapsed_hours),
            "checkpoint": str(outputs.best_checkpoint),
            "run_dir": str(outputs.run_dir),
        }
        rows.append(row)

    rows = sorted(rows, key=lambda x: int(x["T"]))

    json_payload = {"ablation": "depth", "rows": rows}
    save_json(out_root / "depth_ablation.json", json_payload)
    _write_csv(
        out_root / "depth_ablation.csv",
        rows,
        fieldnames=["T", "R@1", "R@3", "R@5", "NDCG@10", "MRR", "training_hours", "checkpoint", "run_dir"],
    )

    try:
        import matplotlib.pyplot as plt

        t_arr = np.array([r["T"] for r in rows], dtype=np.float32)
        r1 = np.array([r["R@1"] for r in rows], dtype=np.float32)
        hrs = np.array([r["training_hours"] for r in rows], dtype=np.float32)

        fig, ax1 = plt.subplots(figsize=(6, 4))
        ax1.plot(t_arr, r1, marker="o", linewidth=2, label="R@1")
        ax1.set_xlabel("Unfolding Steps T")
        ax1.set_ylabel("R@1")
        ax1.grid(alpha=0.3)

        ax2 = ax1.twinx()
        ax2.plot(t_arr, hrs, marker="s", linestyle="--", label="Training Hours", color="tab:orange")
        ax2.set_ylabel("Training Hours")

        fig.tight_layout()
        fig.savefig(out_root / "depth_ablation_plot.png", dpi=180)
        plt.close(fig)
    except Exception:
        pass

    return json_payload


def run_param_ablation(base_cfg: ExperimentConfig, args: argparse.Namespace, out_root: Path) -> dict[str, object]:
    """Evaluate retrieval metrics when each parameter group is ablated."""
    if not args.checkpoint:
        raise ValueError("--checkpoint is required for parameter ablation")

    device = _resolve_device(base_cfg)
    seed_everything(base_cfg.seed)

    datasets = build_datasets(base_cfg.data, seed=base_cfg.seed)

    ckpt, model = load_checkpoint_model(args.checkpoint, device=device)
    mean_ld = float(ckpt.get("mean_length_diameter", 2.5))

    encoded_query = encode_dataset(model, datasets["field_test"], base_cfg, mean_ld, device)
    encoded_ref = encode_dataset(model, datasets["reference"], base_cfg, mean_ld, device)

    if args.theta_stats:
        stats_np = np.load(args.theta_stats)
        stats = type("_Stats", (), {"mean": stats_np["mean"].astype(np.float32), "std": stats_np["std"].astype(np.float32)})()
    else:
        encoded_train = encode_dataset(model, datasets["field_train"], base_cfg, mean_ld, device)
        s = compute_theta_stats(encoded_train.theta)
        stats = type("_Stats", (), {"mean": s.mean, "std": s.std})()

    query_std = standardize(encoded_query.theta, stats)
    ref_std = standardize(encoded_ref.theta, stats)

    n = base_cfg.model.profile_bins
    k = base_cfg.model.fourier_k
    idx_ld = [0]
    idx_taper = [1]
    idx_axial = list(range(2, 2 + n))
    idx_infl = [2 + n]
    idx_fourier = list(range(3 + n, 3 + n + k))

    groups = {
        "full": [],
        "w/o L/D ratio": idx_ld,
        "w/o Taper ratio": idx_taper,
        "w/o Axial profile": idx_axial,
        "w/o Inflection count": idx_infl,
        "w/o Fourier descriptors": idx_fourier,
    }

    rows: list[dict[str, object]] = []
    full_r1 = None
    for name, drop_idx in groups.items():
        q = query_std.copy()
        r = ref_std.copy()

        if drop_idx:
            q[:, drop_idx] = 0.0
            r[:, drop_idx] = 0.0

        _, relevance = rank_queries(
            query_theta=q,
            ref_theta=r,
            query_labels=encoded_query.labels,
            ref_labels=encoded_ref.labels,
        )
        metrics = summarize_retrieval_metrics(relevance, topk=base_cfg.evaluation.topk)
        dss = domain_separation_score(
            field_embeddings=q,
            field_labels=encoded_query.labels,
            ref_embeddings=r,
            ref_labels=encoded_ref.labels,
        )

        r1 = float(metrics.get("R@1", 0.0))
        if name == "full":
            full_r1 = r1

        row = {
            "configuration": name,
            "R@1": r1,
            "R@3": float(metrics.get("R@3", 0.0)),
            "R@5": float(metrics.get("R@5", 0.0)),
            "NDCG@10": float(metrics.get("NDCG@10", 0.0)),
            "DSS": float(dss),
            "MRR": float(metrics.get("MRR", 0.0)),
        }
        rows.append(row)

    if full_r1 is None:
        full_r1 = 0.0
    for row in rows:
        row["delta_R@1"] = float(row["R@1"] - full_r1)

    json_payload = {"ablation": "shape_parameters", "rows": rows}
    save_json(out_root / "parameter_ablation.json", json_payload)
    _write_csv(
        out_root / "parameter_ablation.csv",
        rows,
        fieldnames=[
            "configuration",
            "R@1",
            "delta_R@1",
            "R@3",
            "R@5",
            "NDCG@10",
            "DSS",
            "MRR",
        ],
    )

    try:
        import matplotlib.pyplot as plt

        names = [r["configuration"] for r in rows]
        vals = [r["R@1"] for r in rows]

        fig, ax = plt.subplots(figsize=(9, 4))
        ax.bar(np.arange(len(names)), vals)
        ax.set_xticks(np.arange(len(names)))
        ax.set_xticklabels(names, rotation=25, ha="right")
        ax.set_ylabel("R@1")
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_root / "parameter_ablation_plot.png", dpi=180)
        plt.close(fig)
    except Exception:
        pass

    return json_payload


def main() -> None:
    """Run depth and parameter group ablation experiments."""
    args = _parse_args()
    base_cfg = load_config(args.config)

    out_root = ensure_dir(args.output_dir)

    outputs: dict[str, object] = {}
    if args.mode in {"depth", "all"}:
        outputs["depth"] = run_depth_ablation(base_cfg, args, out_root)
    if args.mode in {"params", "all"}:
        outputs["params"] = run_param_ablation(base_cfg, args, out_root)

    save_json(out_root / "ablation_summary.json", outputs)
    print(json.dumps({"output_dir": str(out_root), "modes": list(outputs.keys())}, indent=2))


if __name__ == "__main__":
    main()
