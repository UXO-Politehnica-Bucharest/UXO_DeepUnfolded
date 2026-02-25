#!/usr/bin/env python3
"""Prepare real CTX/CATUXO manifests and instance masks end-to-end."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CTX_ROOT = "datasets/ctxuxo"
DEFAULT_CAT_ROOT = "datasets/catuxo"
DEFAULT_PREPARED_ROOT = "prepared"
DEFAULT_MANIFEST_DIR = "data"
DEFAULT_CTX_SPLITS = "train,valid,test"
DEFAULT_CAT_SPLITS = "train,val,test"
DEFAULT_SAM2_MODEL_ID = "facebook/sam2-hiera-small"
DEFAULT_DEVICE = "cuda"
DEFAULT_BACKEND = "transformers"
DEFAULT_ULTRALYTICS_WEIGHTS = "sam2_s.pt"
DEFAULT_CAT_LABELS = "all"


def _parse_args() -> argparse.Namespace:
    """Parse command-line arguments for full real-data preparation."""

    parser = argparse.ArgumentParser(description="Prepare CTX field and CATUXO reference manifests")
    parser.add_argument("--ctx-root", type=str, default=DEFAULT_CTX_ROOT)
    parser.add_argument("--cat-root", type=str, default=DEFAULT_CAT_ROOT)
    parser.add_argument("--prepared-root", type=str, default=DEFAULT_PREPARED_ROOT)
    parser.add_argument("--manifest-dir", type=str, default=DEFAULT_MANIFEST_DIR)
    parser.add_argument("--ctx-splits", type=str, default=DEFAULT_CTX_SPLITS)
    parser.add_argument("--cat-splits", type=str, default=DEFAULT_CAT_SPLITS)
    parser.add_argument("--cat-json", type=str, default=None)
    parser.add_argument("--cat-images-root", type=str, default=None)
    parser.add_argument("--cat-classes", type=str, default=None, help="Alias for --cat-labels.")
    parser.add_argument("--cat-labels", type=str, default=DEFAULT_CAT_LABELS)
    parser.add_argument("--no-cat-dedupe-id", action="store_true")
    parser.add_argument("--sam2-model-id", type=str, default=DEFAULT_SAM2_MODEL_ID)
    parser.add_argument("--device", type=str, default=DEFAULT_DEVICE)
    parser.add_argument("--backend", type=str, default=DEFAULT_BACKEND, choices=["transformers", "ultralytics"])
    parser.add_argument("--ultralytics-weights", type=str, default=DEFAULT_ULTRALYTICS_WEIGHTS)
    parser.add_argument("--max-cat-images", type=int, default=0)
    parser.add_argument("--save-debug", action="store_true")
    parser.add_argument("--skip-ctx", action="store_true")
    parser.add_argument("--skip-cat", action="store_true")
    return parser.parse_args()


def _run(command: list[str]) -> None:
    """Execute one subprocess command and fail fast on non-zero exit."""

    subprocess.run(command, check=True)


def _manifest_stats(path: Path) -> dict[str, int | str]:
    """Return lightweight statistics for a manifest CSV."""

    if not path.exists():
        return {"path": path.as_posix(), "rows": 0}

    with path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = sum(1 for _ in reader)
    return {"path": path.as_posix(), "rows": int(rows)}


def main() -> None:
    """Run CTX and CATUXO preparation as one reproducible pipeline."""

    args = _parse_args()

    manifest_dir = Path(args.manifest_dir)
    prepared_root = Path(args.prepared_root)
    summary: dict[str, object] = {}
    summary["event"] = "prepare_real_data_start"
    print(json.dumps(summary, indent=2))

    if not args.skip_ctx:
        ctx_output = prepared_root / "ctxuxo_instances"
        command = [
            sys.executable,
            str(ROOT / "scripts" / "prepare_ctxuxo_instances.py"),
            "--ctx-root",
            args.ctx_root,
            "--output-root",
            str(ctx_output),
            "--manifest-dir",
            str(manifest_dir),
            "--splits",
            args.ctx_splits,
        ]
        print(json.dumps({"event": "run_prepare_ctx", "command": command}))
        _run(command)
        summary["ctx"] = {
            "train": _manifest_stats(manifest_dir / "ctx_train.csv"),
            "val": _manifest_stats(manifest_dir / "ctx_val.csv"),
            "test": _manifest_stats(manifest_dir / "ctx_test.csv"),
        }

    if not args.skip_cat:
        cat_output = prepared_root / "catuxo_instances"
        cat_manifest = manifest_dir / "catuxo_reference.csv"
        command = [
            sys.executable,
            str(ROOT / "scripts" / "prepare_catuxo_sam2_instances.py"),
            "--cat-root",
            args.cat_root,
            "--output-root",
            str(cat_output),
            "--manifest-path",
            str(cat_manifest),
            "--splits",
            args.cat_splits,
            "--sam2-model-id",
            args.sam2_model_id,
            "--device",
            args.device,
            "--backend",
            args.backend,
            "--ultralytics-weights",
            args.ultralytics_weights,
            "--labels",
            args.cat_classes if (args.cat_classes and args.cat_classes.strip()) else args.cat_labels,
        ]
        if args.cat_json:
            command.extend(["--cat-json", args.cat_json])
        if args.cat_images_root:
            command.extend(["--images-root", args.cat_images_root])
        if args.no_cat_dedupe_id:
            command.append("--no-dedupe-id")
        if args.max_cat_images > 0:
            command.extend(["--max-images", str(args.max_cat_images)])
        if args.save_debug:
            command.append("--save-debug")
        print(json.dumps({"event": "run_prepare_cat", "command": command}))
        _run(command)
        summary["catuxo_reference"] = _manifest_stats(cat_manifest)

    summary["note"] = (
        "CATUXO reference preparation supports all CAT families by default in JSON mode "
        "(--cat-labels all) and can be filtered via --cat-labels."
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
