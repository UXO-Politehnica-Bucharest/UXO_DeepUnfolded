#!/usr/bin/env python3
"""Unified entry point for train/eval/quickstart commands."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path



def main() -> None:
    """Dispatch to the appropriate script based on the subcommand."""
    parser = argparse.ArgumentParser(description="UXO unfolded pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="Run training")
    train.add_argument("--config", required=True)
    train.add_argument("--run-name", default=None)

    evaluate = sub.add_parser("eval", help="Run retrieval evaluation")
    evaluate.add_argument("--config", required=True)
    evaluate.add_argument("--checkpoint", required=True)
    evaluate.add_argument("--theta-stats", default=None)

    quick = sub.add_parser("quickstart", help="Run synthetic quickstart")
    quick.add_argument("--config", default="configs/synthetic_quickstart.yaml")
    quick.add_argument("--run-name", default="synthetic_quickstart")

    bench = sub.add_parser("benchmark", help="Run baseline benchmark suite")
    bench.add_argument("--config", required=True)
    bench.add_argument("--run-name", default="baseline_benchmarks")
    bench.add_argument(
        "--methods",
        default="direct_shape,prototypical,siamese,cnn_cosine",
    )

    visualize = sub.add_parser("visualize", help="Generate qualitative visualizations")
    visualize.add_argument("--config", required=True)
    visualize.add_argument("--split", default="field_test")
    visualize.add_argument("--num-samples", default="8")
    visualize.add_argument("--output-dir", default="outputs/qualitative")
    visualize.add_argument("--checkpoint", default=None)
    visualize.add_argument("--theta-stats", default=None)

    ablation = sub.add_parser("ablation", help="Run unfolded ablations")
    ablation.add_argument("--config", required=True)
    ablation.add_argument("--mode", default="all")
    ablation.add_argument("--output-dir", default="outputs/ablations")
    ablation.add_argument("--checkpoint", default=None)
    ablation.add_argument("--theta-stats", default=None)

    latency = sub.add_parser("latency", help="Run latency benchmark")
    latency.add_argument("--config", required=True)
    latency.add_argument("--benchmark-results", required=True)
    latency.add_argument("--num-queries", default="100")
    latency.add_argument("--output-json", default=None)
    latency.add_argument("--unfolded-checkpoint", default=None)
    latency.add_argument("--unfolded-theta-stats", default=None)

    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    src_path = str(root / "src")
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = src_path if not existing else f"{src_path}:{existing}"

    if args.command == "train":
        cmd = [sys.executable, str(root / "scripts" / "train_unfolded.py"), "--config", args.config]
        if args.run_name:
            cmd.extend(["--run-name", args.run_name])
    elif args.command == "eval":
        cmd = [
            sys.executable,
            str(root / "scripts" / "eval_retrieval.py"),
            "--config",
            args.config,
            "--checkpoint",
            args.checkpoint,
        ]
        if args.theta_stats:
            cmd.extend(["--theta-stats", args.theta_stats])
    elif args.command == "benchmark":
        cmd = [
            sys.executable,
            str(root / "scripts" / "run_benchmarks.py"),
            "--config",
            args.config,
            "--run-name",
            args.run_name,
            "--methods",
            args.methods,
        ]
    elif args.command == "visualize":
        cmd = [
            sys.executable,
            str(root / "scripts" / "visualize_qualitative.py"),
            "--config",
            args.config,
            "--split",
            args.split,
            "--num-samples",
            args.num_samples,
            "--output-dir",
            args.output_dir,
        ]
        if args.checkpoint:
            cmd.extend(["--checkpoint", args.checkpoint])
        if args.theta_stats:
            cmd.extend(["--theta-stats", args.theta_stats])
    elif args.command == "ablation":
        cmd = [
            sys.executable,
            str(root / "scripts" / "run_unfolded_ablation.py"),
            "--config",
            args.config,
            "--mode",
            args.mode,
            "--output-dir",
            args.output_dir,
        ]
        if args.checkpoint:
            cmd.extend(["--checkpoint", args.checkpoint])
        if args.theta_stats:
            cmd.extend(["--theta-stats", args.theta_stats])
    elif args.command == "latency":
        cmd = [
            sys.executable,
            str(root / "scripts" / "benchmark_latency.py"),
            "--config",
            args.config,
            "--benchmark-results",
            args.benchmark_results,
            "--num-queries",
            args.num_queries,
        ]
        if args.output_json:
            cmd.extend(["--output-json", args.output_json])
        if args.unfolded_checkpoint:
            cmd.extend(["--unfolded-checkpoint", args.unfolded_checkpoint])
        if args.unfolded_theta_stats:
            cmd.extend(["--unfolded-theta-stats", args.unfolded_theta_stats])
    else:
        cmd = [
            sys.executable,
            str(root / "scripts" / "quickstart_synthetic.py"),
            "--config",
            args.config,
            "--run-name",
            args.run_name,
        ]

    print(" ".join(cmd))
    subprocess.run(cmd, check=True, env=env)


if __name__ == "__main__":
    main()
