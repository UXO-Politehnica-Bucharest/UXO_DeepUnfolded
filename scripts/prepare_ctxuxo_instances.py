#!/usr/bin/env python3
"""Prepare CTX-UXO instance masks from YOLO segmentation labels."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw



DEFAULT_CTX_ROOT = "datasets/ctxuxo"
DEFAULT_OUTPUT_ROOT = "prepared/ctxuxo_instances"
DEFAULT_MANIFEST_DIR = "data"
DEFAULT_SPLITS = "train,valid,test"
CANONICAL_LABELS = {
    "projectile": "projectile",
    "mortarbomb": "mortar_bomb",
    "grenade": "grenade",
}
FALLBACK_CLASS_ID_MAP = {8: "projectile", 7: "mortar_bomb", 5: "grenade"}
SPLIT_TO_MANIFEST = {
    "train": "ctx_train.csv",
    "valid": "ctx_val.csv",
    "val": "ctx_val.csv",
    "test": "ctx_test.csv",
}
MIN_LABEL_LINE_TOKENS = 7
MIN_POLYGON_COORDS = 6
SUPPORTED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@dataclass
class InstanceRow:
    """Represent one prepared instance row for manifest export."""

    path: str
    label: str
    image_id: str
    sample_id: str
    domain: str
    rgb_path: str


def _parse_args() -> argparse.Namespace:
    """Parse command-line arguments for CTX-UXO preparation."""

    parser = argparse.ArgumentParser(description="Prepare CTX-UXO instance masks")
    parser.add_argument("--ctx-root", type=str, default=DEFAULT_CTX_ROOT)
    parser.add_argument("--output-root", type=str, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--manifest-dir", type=str, default=DEFAULT_MANIFEST_DIR)
    parser.add_argument("--splits", type=str, default=DEFAULT_SPLITS)
    return parser.parse_args()


def _normalize_name(name: str) -> str:
    """Normalize class names for robust matching."""

    return "".join(ch for ch in name.lower() if ch.isalnum())


def _load_ctx_name_map(ctx_root: Path) -> dict[int, str]:
    """Load CTX class id to canonical label map from data.yaml."""

    data_yaml = ctx_root / "data.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(f"Missing CTX data.yaml: {data_yaml}")

    with data_yaml.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)

    names = payload.get("names", [])
    if isinstance(names, dict):
        ordered = [names[k] for k in sorted(names)]
    else:
        ordered = list(names)

    mapping: dict[int, str] = {}
    for idx, raw in enumerate(ordered):
        key = _normalize_name(str(raw))
        if key in CANONICAL_LABELS:
            mapping[idx] = CANONICAL_LABELS[key]

    for cid, cname in FALLBACK_CLASS_ID_MAP.items():
        if cid not in mapping:
            mapping[cid] = cname

    return mapping


def _parse_label_line(line: str) -> tuple[int, np.ndarray] | None:
    """Parse one YOLO segmentation line into class id and polygon array."""

    parts = line.strip().split()
    if len(parts) < MIN_LABEL_LINE_TOKENS:
        return None

    class_id = int(float(parts[0]))
    coords = np.array([float(x) for x in parts[1:]], dtype=np.float32)
    if coords.size < MIN_POLYGON_COORDS or coords.size % 2 != 0:
        return None

    return class_id, coords


def _yolo_polygon_to_pixels(coords: np.ndarray, width: int, height: int) -> np.ndarray:
    """Convert normalized YOLO polygon coordinates to clipped pixel points."""

    xs = np.clip(coords[0::2] * float(width), 0.0, float(width - 1))
    ys = np.clip(coords[1::2] * float(height), 0.0, float(height - 1))
    points = np.stack([xs, ys], axis=1)
    return points.astype(np.float32)


def _polygon_to_mask(points: np.ndarray, width: int, height: int) -> np.ndarray:
    """Rasterize polygon points to a binary mask."""

    image = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(image)
    tuples = [(float(p[0]), float(p[1])) for p in points]
    draw.polygon(tuples, fill=255)
    arr = np.array(image, dtype=np.uint8)
    return arr > 0


def _iter_image_label_pairs(split_root: Path) -> list[tuple[Path, Path]]:
    """Collect aligned image-label pairs for one CTX split."""

    image_dir = split_root / "images"
    label_dir = split_root / "labels"
    if not image_dir.exists() or not label_dir.exists():
        raise FileNotFoundError(f"Missing split folders in {split_root}")

    pairs: list[tuple[Path, Path]] = []
    image_paths = sorted(
        p
        for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
    )
    for image_path in image_paths:
        label_path = label_dir / f"{image_path.stem}.txt"
        if label_path.exists():
            pairs.append((image_path, label_path))
    return pairs


def _write_manifest(path: Path, rows: list[InstanceRow]) -> None:
    """Write prepared instance rows to CSV manifest."""

    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["path", "label", "image_id", "sample_id", "domain", "rgb_path"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "path": row.path,
                    "label": row.label,
                    "image_id": row.image_id,
                    "sample_id": row.sample_id,
                    "domain": row.domain,
                    "rgb_path": row.rgb_path,
                }
            )


def _prepare_split(
    split_name: str,
    ctx_root: Path,
    output_root: Path,
    class_map: dict[int, str],
) -> tuple[list[InstanceRow], dict[str, int]]:
    """Prepare one split and return manifest rows with summary statistics."""

    split_root = ctx_root / split_name
    pairs = _iter_image_label_pairs(split_root)

    output_split = output_root / split_name / "masks"
    output_split.mkdir(parents=True, exist_ok=True)

    rows: list[InstanceRow] = []
    summary = {
        "images_seen": 0,
        "instances_total": 0,
        "instances_kept": 0,
        "instances_skipped_class": 0,
        "instances_skipped_parse": 0,
    }

    for image_path, label_path in pairs:
        summary["images_seen"] += 1
        with Image.open(image_path) as img:
            width, height = img.size

        lines = label_path.read_text(encoding="utf-8").splitlines()
        kept_in_image = 0
        for line_idx, line in enumerate(lines):
            parsed = _parse_label_line(line)
            if parsed is None:
                summary["instances_skipped_parse"] += 1
                continue

            class_id, coords = parsed
            summary["instances_total"] += 1
            if class_id not in class_map:
                summary["instances_skipped_class"] += 1
                continue

            points = _yolo_polygon_to_pixels(coords, width=width, height=height)
            mask = _polygon_to_mask(points, width=width, height=height)

            label = class_map[class_id]
            sample_id = f"ctx_{split_name}_{image_path.stem}_{line_idx:04d}"
            image_id = image_path.stem
            mask_name = f"{image_path.stem}__inst_{line_idx:04d}.png"
            mask_path = output_split / mask_name

            Image.fromarray(mask.astype(np.uint8) * 255).save(mask_path)
            rows.append(
                InstanceRow(
                    path=str(mask_path.as_posix()),
                    label=label,
                    image_id=image_id,
                    sample_id=sample_id,
                    domain="field",
                    rgb_path=str(image_path.as_posix()),
                )
            )
            kept_in_image += 1
            summary["instances_kept"] += 1

        if kept_in_image == 0:
            continue

    return rows, summary


def main() -> None:
    """Run CTX-UXO preparation for all requested splits."""

    args = _parse_args()
    ctx_root = Path(args.ctx_root)
    output_root = Path(args.output_root)
    manifest_dir = Path(args.manifest_dir)

    print(
        json.dumps(
            {
                "event": "prepare_ctxuxo_start",
                "ctx_root": ctx_root.as_posix(),
                "output_root": output_root.as_posix(),
                "manifest_dir": manifest_dir.as_posix(),
                "splits": args.splits,
            }
        )
    )

    class_map = _load_ctx_name_map(ctx_root)

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    full_summary: dict[str, dict[str, object]] = {}

    for split in splits:
        rows, summary = _prepare_split(
            split_name=split,
            ctx_root=ctx_root,
            output_root=output_root,
            class_map=class_map,
        )

        manifest_name = SPLIT_TO_MANIFEST.get(split, f"ctx_{split}.csv")
        manifest_path = manifest_dir / manifest_name
        _write_manifest(manifest_path, rows)

        full_summary[split] = summary
        full_summary[split]["manifest_rows"] = len(rows)
        full_summary[split]["manifest_path"] = manifest_path.as_posix()

    print(
        json.dumps(
            {
                "class_map": class_map,
                "summary": full_summary,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
