#!/usr/bin/env python3
"""Run a full synthetic train+eval cycle for reproducibility checks."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path



def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Synthetic quickstart")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/synthetic_quickstart.yaml",
        help="Config file for synthetic run",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="synthetic_quickstart",
        help="Output run name",
    )
    return parser.parse_args()


def _run(cmd: list[str]) -> None:
    """Execute synthetic training followed by evaluation."""
    print("$", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    """Run synthetic data training and evaluation end-to-end."""
    args = _parse_args()
    root = Path(__file__).resolve().parents[1]

    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    src_path = str(root / "src")
    env["PYTHONPATH"] = src_path if not existing else f"{src_path}:{existing}"

    train_cmd = [
        sys.executable,
        str(root / "scripts" / "train_unfolded.py"),
        "--config",
        str(root / args.config),
        "--run-name",
        args.run_name,
    ]
    print("$", " ".join(train_cmd))
    subprocess.run(train_cmd, check=True, env=env)

    checkpoint = root / "outputs" / args.run_name / "checkpoints" / "best.pt"
    theta_stats = root / "outputs" / args.run_name / "theta_stats.npz"

    eval_cmd = [
        sys.executable,
        str(root / "scripts" / "eval_retrieval.py"),
        "--config",
        str(root / args.config),
        "--checkpoint",
        str(checkpoint),
        "--theta-stats",
        str(theta_stats),
    ]
    print("$", " ".join(eval_cmd))
    subprocess.run(eval_cmd, check=True, env=env)

    print(f"Quickstart completed. Outputs in: {root / 'outputs' / args.run_name}")


if __name__ == "__main__":
    main()
