#!/usr/bin/env python3
"""Prepare CATUXO reference instance masks using SAM2-small."""

from __future__ import annotations

import argparse
import csv
import json
import time as time_module
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
import torch
from PIL import Image
from scipy import ndimage as ndi
from skimage import morphology



DEFAULT_CAT_ROOT = "datasets/catuxo"
DEFAULT_OUTPUT_ROOT = "prepared/catuxo_instances"
DEFAULT_MANIFEST_PATH = "data/catuxo_reference.csv"
DEFAULT_CAT_JSON_FILENAME = "cat_uxo_all.json"
DEFAULT_SPLITS = "train,val,test"
DEFAULT_SAM2_MODEL_ID = "facebook/sam2-hiera-small"
DEFAULT_DEVICE = "cuda"
SAM2_CENTER_BOX_FRAC = 0.62
DEFAULT_MAX_IMAGES = 0
DEFAULT_BACKEND = "transformers"
DEFAULT_ULTRALYTICS_WEIGHTS = "sam2_s.pt"
DEFAULT_LABELS = "all"
DEFAULT_JSON_SPLIT_NAME = "all"
DEFAULT_MAX_INSTANCES_PER_IMAGE = 1
DEFAULT_PROGRESS_EVERY = 25
DEFAULT_CENTER_FALLBACK_MIN_AREA_FRAC = 0.10
USE_TRANSFORMERS_POST_PROCESS_MASKS = False
CENTER_BOX_FRAC_MIN = 0.25
CENTER_BOX_FRAC_MAX = 0.95
CENTRAL_WINDOW_LOW_FRAC = 0.2
CENTRAL_WINDOW_HIGH_FRAC = 0.8
BORDER_BAND_FRAC = 0.04
SCORE_WEIGHT_CENTRAL_RATIO = 0.2
SCORE_WEIGHT_BORDER_RATIO = 0.15
REFINE_CLOSING_RADIUS = 3
MASK_DEDUP_IOU_THRESHOLD = 0.995
RAW_OVERLAY_COLOR = np.array([255, 64, 64], dtype=np.uint8)
REFINED_OVERLAY_COLOR = np.array([64, 255, 64], dtype=np.uint8)

SUPPORTED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
FAMILY_LABEL_MAP = {
    "projectile": "projectile",
    "projectiles": "projectile",
    "mortar": "mortar_bomb",
    "mortars": "mortar_bomb",
    "mortarbomb": "mortar_bomb",
    "grenade": "grenade",
    "grenades": "grenade",
    "landmine": "landmine",
    "landmines": "landmine",
    "submunition": "submunition",
    "submunitions": "submunition",
    "aircraftbomb": "aircraft_bomb",
    "aircraftbombs": "aircraft_bomb",
    "rocket": "rocket",
    "rockets": "rocket",
    "missile": "missile",
    "missiles": "missile",
    "firingdevice": "firing_device",
    "firingdevices": "firing_device",
    "fuze": "fuze",
    "fuzes": "fuze",
    "naval": "naval_device",
    "navaldevice": "naval_device",
    "navaldevices": "naval_device",
    "salw": "salw",
    "ucav": "ucav",
    "afv": "afv",
    "misc": "misc",
    "ied": "ied",
    "ieds": "ied",
}


@dataclass
class InstanceRow:
    """Represent one prepared reference row for manifest export."""

    path: str
    label: str
    image_id: str
    sample_id: str
    domain: str
    rgb_path: str


@dataclass
class Sam2MaskOutput:
    """Store SAM2 output candidate masks for one image."""

    masks: list[np.ndarray]
    scores: list[float]


@dataclass
class CatImageRecord:
    """Represent one CATUXO source image to segment."""

    split: str
    label: str
    image_path: Path
    item_id: str
    source_file: str
    category: str


def _parse_args() -> argparse.Namespace:
    """Parse command-line arguments for CATUXO SAM2 preparation."""

    parser = argparse.ArgumentParser(description="Prepare CATUXO masks with SAM2-small")
    parser.add_argument("--cat-root", type=str, default=DEFAULT_CAT_ROOT)
    parser.add_argument(
        "--cat-json",
        type=str,
        default=None,
        help=(
            "Optional CATUXO JSON path. If omitted, script auto-detects "
            f"{DEFAULT_CAT_JSON_FILENAME} under --cat-root."
        ),
    )
    parser.add_argument(
        "--images-root",
        type=str,
        default=None,
        help="Optional root path for local image paths stored in CATUXO JSON.",
    )
    parser.add_argument("--output-root", type=str, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--manifest-path", type=str, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--splits", type=str, default=DEFAULT_SPLITS)
    parser.add_argument(
        "--classes",
        type=str,
        default=None,
        help="Alias for --labels. Example: projectile,mortar_bomb,grenade",
    )
    parser.add_argument(
        "--labels",
        type=str,
        default=DEFAULT_LABELS,
        help="Comma-separated labels to keep, or 'all' (default: all).",
    )
    parser.add_argument(
        "--json-split-name",
        type=str,
        default=DEFAULT_JSON_SPLIT_NAME,
        help="Virtual split name used in JSON mode (default: all).",
    )
    parser.add_argument(
        "--no-dedupe-id",
        action="store_true",
        help="Disable deduplication by CAT item id in JSON mode.",
    )
    parser.add_argument(
        "--max-instances-per-image",
        type=int,
        default=DEFAULT_MAX_INSTANCES_PER_IMAGE,
        help="Keep the top N centered connected components per image (default: 1).",
    )
    parser.add_argument(
        "--center-fallback-min-area-frac",
        type=float,
        default=DEFAULT_CENTER_FALLBACK_MIN_AREA_FRAC,
        help=(
            "If selected centered instance area is below this image fraction, "
            "fallback to largest-instance selection for that image (default: 0.10)."
        ),
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=DEFAULT_PROGRESS_EVERY,
        help="Print progress every N processed images (default: 25).",
    )
    parser.add_argument("--sam2-model-id", type=str, default=DEFAULT_SAM2_MODEL_ID)
    parser.add_argument("--device", type=str, default=DEFAULT_DEVICE)
    parser.add_argument("--save-debug", action="store_true")
    parser.add_argument("--max-images", type=int, default=DEFAULT_MAX_IMAGES)
    parser.add_argument("--backend", type=str, default=DEFAULT_BACKEND, choices=["transformers", "ultralytics"])
    parser.add_argument("--ultralytics-weights", type=str, default=DEFAULT_ULTRALYTICS_WEIGHTS)
    return parser.parse_args()


def _resolve_device(device_name: str) -> torch.device:
    """Resolve a torch device from string preference."""

    if device_name.startswith("cuda") and torch.cuda.is_available():
        return torch.device(device_name)
    return torch.device("cpu")


def _canonical_from_folder(folder_name: str) -> str | None:
    """Map legacy CATUXO folder names to canonical class labels."""

    return FAMILY_LABEL_MAP.get(_normalize_token(folder_name))


def _normalize_token(value: str) -> str:
    """Normalize free-form label/category tokens to alphanumeric lowercase."""

    return "".join(ch for ch in value.lower() if ch.isalnum())


def _parse_label_filter(raw: str) -> set[str] | None:
    """Parse optional label filter from CLI."""

    value = raw.strip().lower()
    if value in {"", "all", "*"}:
        return None

    labels: set[str] = set()
    for token in (part.strip() for part in raw.split(",")):
        if not token:
            continue
        normalized = _normalize_token(token)
        mapped = FAMILY_LABEL_MAP.get(normalized, normalized)
        labels.add(mapped)

    return labels or None


def _canonical_from_category_or_source(category: str, source_file: str) -> str | None:
    """Infer canonical label from CATUXO category or source file."""

    category = category.strip()
    if category:
        family = category.split("-", 1)[0].strip()
        mapped = FAMILY_LABEL_MAP.get(_normalize_token(family))
        if mapped is not None:
            return mapped

    source_stem = Path(source_file).stem if source_file else ""
    source_norm = _normalize_token(source_stem)
    for key, value in FAMILY_LABEL_MAP.items():
        if key and key in source_norm:
            return value
    return None


def _iter_items_from_json(payload: Any) -> list[dict[str, Any]]:
    """Extract list-like item payload from CATUXO JSON."""

    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]

    if isinstance(payload, dict):
        for key in ("items", "data", "records", "entries"):
            value = payload.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
    raise ValueError("Unsupported CATUXO JSON structure. Expected list or dict with items/data/records/entries.")


def _build_image_basename_index(roots: list[Path]) -> dict[str, list[Path]]:
    """Index local image files by basename for robust path resolution."""

    index: dict[str, list[Path]] = {}
    seen_roots: set[Path] = set()
    for root in roots:
        if root in seen_roots or not root.exists():
            continue
        seen_roots.add(root)
        for path in root.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in SUPPORTED_IMAGE_SUFFIXES:
                continue
            key = path.name.lower()
            index.setdefault(key, []).append(path.resolve())
    return index


def _resolve_local_image_path(
    item: dict[str, Any],
    roots: list[Path],
    basename_index: dict[str, list[Path]],
) -> Path | None:
    """Resolve one CATUXO local image path from mixed metadata fields."""

    candidate_fields = ["image_local_path", "image_local", "image_path"]
    candidates: list[str] = []
    for field in candidate_fields:
        raw = item.get(field)
        if isinstance(raw, str) and raw.strip():
            candidates.append(raw.strip().replace("\\", "/"))

    remote = item.get("image_remote_url") or item.get("image_url") or ""
    if isinstance(remote, str) and remote.strip():
        parsed = urlparse(remote.strip())
        remote_name = Path(parsed.path).name
        if remote_name:
            candidates.append(remote_name)

    for raw in candidates:
        path_obj = Path(raw)
        if path_obj.is_absolute() and path_obj.exists():
            return path_obj.resolve()

        for root in roots:
            direct = (root / path_obj).resolve()
            if direct.exists():
                return direct

            by_name = (root / path_obj.name).resolve()
            if path_obj.name and by_name.exists():
                return by_name

        if path_obj.name:
            matches = basename_index.get(path_obj.name.lower(), [])
            if matches:
                return matches[0]

    return None


def _collect_catuxo_images_from_json(
    cat_json_path: Path,
    cat_root: Path,
    images_root: Path,
    split_name: str,
    include_labels: set[str] | None,
    dedupe_id: bool,
) -> tuple[list[CatImageRecord], dict[str, int]]:
    """Collect CATUXO images from JSON metadata with optional label filtering."""

    payload = json.loads(cat_json_path.read_text(encoding="utf-8"))
    items = _iter_items_from_json(payload)

    roots = [images_root.resolve(), cat_root.resolve()]
    basename_index = _build_image_basename_index(roots)

    rows: list[CatImageRecord] = []
    stats = {
        "items_seen": 0,
        "items_kept": 0,
        "items_skipped_filtered_label": 0,
        "items_skipped_unknown_label": 0,
        "items_skipped_missing_local_image": 0,
        "items_skipped_duplicate_id": 0,
        "items_skipped_duplicate_path": 0,
    }

    seen_ids: set[str] = set()
    seen_paths: set[tuple[str, str]] = set()

    for idx, item in enumerate(items):
        stats["items_seen"] += 1
        category = str(item.get("category") or "").strip()
        source_file = str(item.get("source_file") or "").strip()
        label = _canonical_from_category_or_source(category=category, source_file=source_file)
        if label is None:
            stats["items_skipped_unknown_label"] += 1
            continue
        if include_labels is not None and label not in include_labels:
            stats["items_skipped_filtered_label"] += 1
            continue

        raw_id = item.get("id")
        item_id = str(raw_id) if raw_id is not None else f"row_{idx:06d}"
        if dedupe_id and raw_id is not None:
            if item_id in seen_ids:
                stats["items_skipped_duplicate_id"] += 1
                continue
            seen_ids.add(item_id)

        resolved_image = _resolve_local_image_path(item=item, roots=roots, basename_index=basename_index)
        if resolved_image is None:
            stats["items_skipped_missing_local_image"] += 1
            continue

        dedupe_key = (label, str(resolved_image).lower())
        if dedupe_id and raw_id is None and dedupe_key in seen_paths:
            stats["items_skipped_duplicate_path"] += 1
            continue
        seen_paths.add(dedupe_key)

        rows.append(
            CatImageRecord(
                split=split_name,
                label=label,
                image_path=resolved_image,
                item_id=item_id,
                source_file=source_file,
                category=category,
            )
        )
        stats["items_kept"] += 1

    return rows, stats


def _collect_catuxo_images_from_folders(
    cat_root: Path,
    splits: list[str],
    include_labels: set[str] | None,
) -> tuple[list[CatImageRecord], dict[str, int]]:
    """Collect CATUXO images from legacy split/class folder layout."""

    rows: list[CatImageRecord] = []
    stats = {
        "items_seen": 0,
        "items_kept": 0,
        "items_skipped_filtered_label": 0,
        "items_skipped_unknown_label": 0,
        "items_skipped_missing_local_image": 0,
        "items_skipped_duplicate_id": 0,
        "items_skipped_duplicate_path": 0,
    }

    for split in splits:
        split_dir = cat_root / split
        if not split_dir.exists():
            continue

        for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            label = _canonical_from_folder(class_dir.name)
            if label is None:
                stats["items_skipped_unknown_label"] += 1
                continue
            if include_labels is not None and label not in include_labels:
                stats["items_skipped_filtered_label"] += 1
                continue

            for image_path in sorted(class_dir.iterdir()):
                if image_path.suffix.lower() not in SUPPORTED_IMAGE_SUFFIXES:
                    continue
                stats["items_seen"] += 1
                rows.append(
                    CatImageRecord(
                        split=split,
                        label=label,
                        image_path=image_path.resolve(),
                        item_id=f"{split}_{image_path.stem}",
                        source_file="",
                        category=class_dir.name,
                    )
                )
                stats["items_kept"] += 1

    return rows, stats


def _build_center_prompts(width: int, height: int, center_box_frac: float) -> tuple[list[list[list[float]]], list[list[list[float]]], list[list[list[int]]]]:
    """Build central point and box prompts for SAM2 prediction."""

    frac = float(np.clip(center_box_frac, CENTER_BOX_FRAC_MIN, CENTER_BOX_FRAC_MAX))
    cx = width / 2.0
    cy = height / 2.0
    half_w = width * frac / 2.0
    half_h = height * frac / 2.0

    x1 = max(0.0, cx - half_w)
    y1 = max(0.0, cy - half_h)
    x2 = min(float(width - 1), cx + half_w)
    y2 = min(float(height - 1), cy + half_h)

    point_prompts = [[[ [cx, cy] ]]]
    box_prompts = [[[x1, y1, x2, y2]]]
    point_labels = [[[1]]]
    return point_prompts, box_prompts, point_labels


def _safe_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Move tensor entries from processor batch to the target device."""

    moved: dict[str, Any] = {}
    for key, value in batch.items():
        if hasattr(value, "to"):
            moved[key] = value.to(device)
        else:
            moved[key] = value
    return moved


def _pick_first_present(mapping: dict[str, Any], keys: list[str]) -> Any | None:
    """Return the first present value for candidate keys from a mapping."""

    for key in keys:
        if key in mapping:
            return mapping[key]
    return None


def _to_size_tensor(
    value: Any,
    fallback_h: int,
    fallback_w: int,
    batch_size: int,
) -> torch.Tensor:
    """Convert unknown size payloads to a rank-2 int64 tensor [B, 2]."""

    if value is None:
        arr = np.repeat(
            np.array([[fallback_h, fallback_w]], dtype=np.int64),
            repeats=max(1, int(batch_size)),
            axis=0,
        )
        return torch.from_numpy(arr)

    if hasattr(value, "detach"):
        tensor = value.detach().cpu()
        if tensor.ndim == 1:
            tensor = tensor.unsqueeze(0)
        if tensor.ndim > 2:
            tensor = tensor.reshape(-1, tensor.shape[-1])
        if tensor.shape[-1] != 2:
            arr = np.repeat(
                np.array([[fallback_h, fallback_w]], dtype=np.int64),
                repeats=max(1, int(batch_size)),
                axis=0,
            )
            return torch.from_numpy(arr)
        if tensor.shape[0] == 1 and batch_size > 1:
            tensor = tensor.repeat(batch_size, 1)
        elif tensor.shape[0] > batch_size:
            tensor = tensor[:batch_size]
        return tensor.to(dtype=torch.int64)

    arr = np.asarray(value)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim > 2:
        arr = arr.reshape(-1, arr.shape[-1])

    if arr.shape[-1] != 2:
        arr = np.repeat(
            np.array([[fallback_h, fallback_w]], dtype=np.int64),
            repeats=max(1, int(batch_size)),
            axis=0,
        )
    elif arr.shape[0] == 1 and batch_size > 1:
        arr = np.repeat(arr, repeats=batch_size, axis=0)
    elif arr.shape[0] > batch_size:
        arr = arr[:batch_size]

    return torch.from_numpy(arr.astype(np.int64))


def _flatten_mask_candidates(mask_data: Any) -> np.ndarray:
    """Convert mask outputs to a unified [M, H, W] numpy array."""

    if isinstance(mask_data, list):
        if not mask_data:
            return np.zeros((0, 1, 1), dtype=np.float32)
        mask_data = mask_data[0]

    if hasattr(mask_data, "detach"):
        arr = mask_data.detach().cpu().numpy()
    else:
        arr = np.asarray(mask_data)

    while arr.ndim > 3:
        arr = arr[0]

    if arr.ndim == 2:
        arr = arr[None, :, :]

    if arr.ndim != 3:
        return np.zeros((0, 1, 1), dtype=np.float32)

    return arr.astype(np.float32)


def _flatten_scores(score_data: Any, num_masks: int) -> np.ndarray:
    """Convert SAM score outputs to one score per candidate mask."""

    if score_data is None:
        return np.ones((num_masks,), dtype=np.float32)

    if hasattr(score_data, "detach"):
        arr = score_data.detach().cpu().numpy()
    else:
        arr = np.asarray(score_data)

    while arr.ndim > 1:
        arr = arr[0]

    if arr.ndim == 0:
        arr = np.array([float(arr)], dtype=np.float32)

    arr = arr.astype(np.float32).reshape(-1)
    if arr.size == num_masks:
        return arr

    if arr.size > num_masks:
        return arr[:num_masks]

    if arr.size == 0:
        return np.ones((num_masks,), dtype=np.float32)

    pad = np.full((num_masks - arr.size,), float(arr[-1]), dtype=np.float32)
    return np.concatenate([arr, pad], axis=0)


def _resize_mask_to_image(mask: np.ndarray, height: int, width: int) -> np.ndarray:
    """Resize a candidate mask to the original image size using nearest interpolation."""

    if mask.shape == (height, width):
        return mask.astype(bool)

    mask_u8 = (mask.astype(np.uint8) * 255)
    pil = Image.fromarray(mask_u8)
    resized = pil.resize((int(width), int(height)), resample=Image.NEAREST)
    arr = np.array(resized, dtype=np.uint8)
    return arr > 0


def _mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Compute IoU between two binary masks."""

    inter = int(np.logical_and(mask_a, mask_b).sum())
    union = int(np.logical_or(mask_a, mask_b).sum())
    if union <= 0:
        return 0.0
    return float(inter / union)


def _deduplicate_masks(masks: list[np.ndarray], iou_threshold: float) -> list[np.ndarray]:
    """Drop near-duplicate masks using IoU threshold."""

    unique: list[np.ndarray] = []
    for candidate in masks:
        duplicate = False
        for existing in unique:
            if _mask_iou(candidate, existing) >= iou_threshold:
                duplicate = True
                break
        if not duplicate:
            unique.append(candidate)
    return unique


def _split_connected_components(mask: np.ndarray) -> list[np.ndarray]:
    """Split one mask into connected-component instance masks."""

    labeled, num = ndi.label(mask)
    if num <= 0:
        return []

    components: list[np.ndarray] = []
    for comp_id in range(1, num + 1):
        comp = labeled == comp_id
        if np.any(comp):
            components.append(comp.astype(bool))
    return components


def _component_rank_centered(mask: np.ndarray, width: int, height: int) -> tuple[int, float, int, float]:
    """Rank one component by centrality and size.

    Higher tuple is better:
      1) center pixel covered,
      2) centroid closer to image center,
      3) larger area,
      4) lower border occupancy.
    """

    cy = int(np.clip(height // 2, 0, height - 1))
    cx = int(np.clip(width // 2, 0, width - 1))
    center_hit = int(bool(mask[cy, cx]))

    ys, xs = np.nonzero(mask)
    if xs.size == 0 or ys.size == 0:
        return (0, float("-inf"), 0, float("-inf"))

    centroid_x = float(xs.mean())
    centroid_y = float(ys.mean())
    diag = max(1.0, float(np.hypot(width, height)))
    center_dist = float(np.hypot(centroid_x - cx, centroid_y - cy) / diag)
    neg_center_dist = -center_dist

    area = int(mask.sum())

    border_band = max(1, int(min(height, width) * BORDER_BAND_FRAC))
    border_mask = np.zeros_like(mask, dtype=bool)
    border_mask[:border_band, :] = True
    border_mask[-border_band:, :] = True
    border_mask[:, :border_band] = True
    border_mask[:, -border_band:] = True
    border_ratio = float(mask[border_mask].mean()) if border_mask.any() else 0.0

    return (center_hit, neg_center_dist, area, -border_ratio)


def _select_centered_instances(
    instance_masks: list[np.ndarray],
    width: int,
    height: int,
    max_instances: int,
) -> list[np.ndarray]:
    """Keep the most centered connected components per image."""

    if not instance_masks:
        return []

    max_instances = max(1, int(max_instances))
    ranked = sorted(
        instance_masks,
        key=lambda m: _component_rank_centered(m, width=width, height=height),
        reverse=True,
    )

    selected: list[np.ndarray] = []
    for candidate in ranked:
        duplicate = any(
            _mask_iou(candidate, existing) >= MASK_DEDUP_IOU_THRESHOLD
            for existing in selected
        )
        if duplicate:
            continue
        selected.append(candidate)
        if len(selected) >= max_instances:
            break

    return selected


def _select_largest_instances(
    instance_masks: list[np.ndarray],
    max_instances: int,
) -> list[np.ndarray]:
    """Keep the largest connected components per image."""

    if not instance_masks:
        return []

    max_instances = max(1, int(max_instances))
    ranked = sorted(instance_masks, key=lambda m: int(m.sum()), reverse=True)

    selected: list[np.ndarray] = []
    for candidate in ranked:
        duplicate = any(
            _mask_iou(candidate, existing) >= MASK_DEDUP_IOU_THRESHOLD
            for existing in selected
        )
        if duplicate:
            continue
        selected.append(candidate)
        if len(selected) >= max_instances:
            break

    return selected


def _score_candidate(mask: np.ndarray, base_score: float, width: int, height: int) -> float:
    """Compute a ranking score for one candidate mask."""

    y1 = int(max(0, height * CENTRAL_WINDOW_LOW_FRAC))
    y2 = int(min(height, height * CENTRAL_WINDOW_HIGH_FRAC))
    x1 = int(max(0, width * CENTRAL_WINDOW_LOW_FRAC))
    x2 = int(min(width, width * CENTRAL_WINDOW_HIGH_FRAC))
    central_ratio = float(mask[y1:y2, x1:x2].mean()) if y2 > y1 and x2 > x1 else 0.0

    border_band = max(1, int(min(height, width) * BORDER_BAND_FRAC))
    border_mask = np.zeros_like(mask, dtype=bool)
    border_mask[:border_band, :] = True
    border_mask[-border_band:, :] = True
    border_mask[:, :border_band] = True
    border_mask[:, -border_band:] = True
    border_ratio = float(mask[border_mask].mean()) if border_mask.any() else 0.0

    score = (
        float(base_score)
        + SCORE_WEIGHT_CENTRAL_RATIO * central_ratio
        - SCORE_WEIGHT_BORDER_RATIO * border_ratio
    )
    return score


def _refine_mask(mask: np.ndarray) -> np.ndarray:
    """Apply morphology cleanup while preserving all connected components."""

    refined = mask.astype(bool)
    refined = morphology.closing(refined, footprint=morphology.disk(REFINE_CLOSING_RADIUS))
    refined = ndi.binary_fill_holes(refined)
    return refined.astype(bool)


def _make_debug_panel(image_rgb: np.ndarray, raw_mask: np.ndarray, refined_mask: np.ndarray) -> np.ndarray:
    """Create a side-by-side debug panel for segmentation quality control."""

    image = image_rgb.astype(np.uint8)

    raw_overlay = image.copy()
    raw_overlay[raw_mask] = RAW_OVERLAY_COLOR

    refined_overlay = image.copy()
    refined_overlay[refined_mask] = REFINED_OVERLAY_COLOR

    panel = np.concatenate([image, raw_overlay, refined_overlay], axis=1)
    return panel


class Sam2SmallSegmenter:
    """Run SAM2-small inference for single-instance extraction."""

    def __init__(self, model_id: str, device: torch.device, backend: str, ultralytics_weights: str) -> None:
        """Initialize SAM2 backend and model resources."""

        self.model_id = model_id
        self.device = device
        self.backend = backend
        self.ultralytics_weights = ultralytics_weights

        self.processor = None
        self.model = None
        self.ultra_model = None

        if backend == "transformers":
            self._init_transformers()
        elif backend == "ultralytics":
            self._init_ultralytics()
        else:
            raise ValueError(f"Unsupported backend: {backend}")

    def _init_transformers(self) -> None:
        """Initialize SAM2 via transformers AutoModelForMaskGeneration."""

        try:
            from transformers import AutoModelForMaskGeneration, AutoProcessor
        except Exception as exc:
            raise RuntimeError(
                "transformers backend is not available. Install transformers>=4.45."
            ) from exc

        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = AutoModelForMaskGeneration.from_pretrained(self.model_id)
        self.model.to(self.device)
        self.model.eval()

    def _init_ultralytics(self) -> None:
        """Initialize SAM2 via ultralytics SAM wrapper."""

        try:
            from ultralytics import SAM
        except Exception as exc:
            raise RuntimeError(
                "ultralytics backend is not available. Install ultralytics."
            ) from exc

        self.ultra_model = SAM(self.ultralytics_weights)

    def _predict_transformers(self, image_rgb: np.ndarray, center_box_frac: float) -> Sam2MaskOutput | None:
        """Predict candidate masks using the transformers SAM2 backend."""

        if self.processor is None or self.model is None:
            raise RuntimeError("Transformers backend is not initialized")

        h, w = image_rgb.shape[:2]
        points, boxes, labels = _build_center_prompts(width=w, height=h, center_box_frac=center_box_frac)

        inputs = self.processor(
            images=image_rgb,
            input_points=points,
            input_boxes=boxes,
            input_labels=labels,
            return_tensors="pt",
        )
        inputs_device = _safe_to_device(inputs, self.device)

        with torch.no_grad():
            outputs = self.model(**inputs_device)

        pred_masks = getattr(outputs, "pred_masks", None)
        if pred_masks is None:
            return None

        pred_cpu = pred_masks.cpu()
        batch_size = int(pred_cpu.shape[0]) if pred_cpu.ndim >= 1 else 1

        image_processor = getattr(self.processor, "image_processor", None)
        if (
            USE_TRANSFORMERS_POST_PROCESS_MASKS
            and image_processor is not None
            and hasattr(image_processor, "post_process_masks")
        ):
            original_sizes_raw = _pick_first_present(
                inputs,
                keys=["original_sizes", "original_size", "image_sizes"],
            )
            reshaped_sizes_raw = _pick_first_present(
                inputs,
                keys=[
                    "reshaped_input_sizes",
                    "reshaped_input_size",
                    "input_sizes",
                    "reshaped_sizes",
                ],
            )
            original_sizes = _to_size_tensor(
                value=original_sizes_raw,
                fallback_h=h,
                fallback_w=w,
                batch_size=batch_size,
            )
            reshaped_sizes = _to_size_tensor(
                value=reshaped_sizes_raw,
                fallback_h=int(pred_cpu.shape[-2]),
                fallback_w=int(pred_cpu.shape[-1]),
                batch_size=batch_size,
            )

            try:
                post = image_processor.post_process_masks(
                    pred_cpu,
                    original_sizes,
                    reshaped_sizes,
                )
            except Exception:
                try:
                    target_sizes = [tuple(int(x) for x in row.tolist()) for row in original_sizes]
                    post = image_processor.post_process_masks(pred_cpu, target_sizes=target_sizes)
                except Exception:
                    post = pred_cpu
        else:
            post = pred_cpu

        mask_candidates = _flatten_mask_candidates(post)
        if mask_candidates.shape[0] == 0:
            return None

        scores = _flatten_scores(getattr(outputs, "iou_scores", None), num_masks=mask_candidates.shape[0])

        scored_masks: list[tuple[float, np.ndarray]] = []
        for idx in range(mask_candidates.shape[0]):
            binary = mask_candidates[idx] > 0.0
            if not np.any(binary):
                continue
            binary = _resize_mask_to_image(binary, height=h, width=w)
            value = _score_candidate(binary, float(scores[idx]), width=w, height=h)
            scored_masks.append((value, binary))

        if not scored_masks:
            return None

        scored_masks.sort(key=lambda item: item[0], reverse=True)
        ordered_masks = [mask for _, mask in scored_masks]
        ordered_scores = [float(score) for score, _ in scored_masks]
        dedup_masks = _deduplicate_masks(ordered_masks, iou_threshold=MASK_DEDUP_IOU_THRESHOLD)
        if not dedup_masks:
            return None

        dedup_scores: list[float] = []
        for mask in dedup_masks:
            for score, candidate in scored_masks:
                if _mask_iou(mask, candidate) >= MASK_DEDUP_IOU_THRESHOLD:
                    dedup_scores.append(float(score))
                    break
            if len(dedup_scores) < len(dedup_masks):
                dedup_scores.append(0.0)

        return Sam2MaskOutput(masks=dedup_masks, scores=dedup_scores)

    def _predict_ultralytics(self, image_rgb: np.ndarray, center_box_frac: float) -> Sam2MaskOutput | None:
        """Predict candidate masks using the ultralytics SAM2 backend."""

        if self.ultra_model is None:
            raise RuntimeError("Ultralytics backend is not initialized")

        h, w = image_rgb.shape[:2]
        points, boxes, labels = _build_center_prompts(width=w, height=h, center_box_frac=center_box_frac)
        box = boxes[0][0]
        point = points[0][0]
        point_label = labels[0][0]

        results = self.ultra_model.predict(
            source=image_rgb,
            bboxes=[box],
            points=[point],
            labels=[point_label],
            verbose=False,
            device=str(self.device),
        )
        if not results:
            return None

        first = results[0]
        masks_obj = getattr(first, "masks", None)
        if masks_obj is None or getattr(masks_obj, "data", None) is None:
            return None

        mask_data = masks_obj.data
        if hasattr(mask_data, "detach"):
            masks = mask_data.detach().cpu().numpy()
        else:
            masks = np.asarray(mask_data)

        if masks.ndim == 2:
            masks = masks[None, :, :]
        if masks.ndim != 3 or masks.shape[0] == 0:
            return None

        scored_masks: list[tuple[float, np.ndarray]] = []
        for i in range(masks.shape[0]):
            binary = masks[i] > 0.5
            if not np.any(binary):
                continue
            binary = _resize_mask_to_image(binary, height=h, width=w)
            score = _score_candidate(binary, base_score=1.0, width=w, height=h)
            scored_masks.append((score, binary))

        if not scored_masks:
            return None

        scored_masks.sort(key=lambda item: item[0], reverse=True)
        ordered_masks = [mask for _, mask in scored_masks]
        ordered_scores = [float(score) for score, _ in scored_masks]
        dedup_masks = _deduplicate_masks(ordered_masks, iou_threshold=MASK_DEDUP_IOU_THRESHOLD)
        if not dedup_masks:
            return None

        dedup_scores: list[float] = []
        for mask in dedup_masks:
            for score, candidate in scored_masks:
                if _mask_iou(mask, candidate) >= MASK_DEDUP_IOU_THRESHOLD:
                    dedup_scores.append(float(score))
                    break
            if len(dedup_scores) < len(dedup_masks):
                dedup_scores.append(0.0)

        return Sam2MaskOutput(masks=dedup_masks, scores=dedup_scores)

    def predict(self, image_rgb: np.ndarray, center_box_frac: float) -> Sam2MaskOutput | None:
        """Predict one central-object mask from an RGB image."""

        if self.backend == "transformers":
            return self._predict_transformers(image_rgb=image_rgb, center_box_frac=center_box_frac)
        return self._predict_ultralytics(image_rgb=image_rgb, center_box_frac=center_box_frac)


def _write_manifest(path: Path, rows: list[InstanceRow]) -> None:
    """Write CATUXO reference manifest rows to CSV."""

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


def _slug_token(value: str) -> str:
    """Convert arbitrary text to a safe token for IDs/file names."""

    token = "".join(ch if ch.isalnum() else "_" for ch in value.strip().lower())
    token = "_".join(part for part in token.split("_") if part)
    return token or "unknown"


def _format_elapsed(seconds: float) -> str:
    total = int(max(0.0, seconds))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def main() -> None:
    """Run CATUXO SAM2-small extraction and manifest generation."""

    args = _parse_args()
    device = _resolve_device(args.device)

    cat_root = Path(args.cat_root).resolve()
    cat_json_path = Path(args.cat_json).resolve() if args.cat_json else (cat_root / DEFAULT_CAT_JSON_FILENAME).resolve()
    images_root = Path(args.images_root).resolve() if args.images_root else cat_root
    output_root = Path(args.output_root)
    manifest_path = Path(args.manifest_path)
    raw_filter = args.classes if (args.classes is not None and args.classes.strip()) else args.labels
    include_labels = _parse_label_filter(raw_filter)
    dedupe_id = not bool(args.no_dedupe_id)
    center_fallback_min_area_frac = float(
        np.clip(args.center_fallback_min_area_frac, 0.0, 1.0)
    )

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    mode = "json" if cat_json_path.exists() else "legacy_folders"
    if mode == "json":
        images, collect_stats = _collect_catuxo_images_from_json(
            cat_json_path=cat_json_path,
            cat_root=cat_root,
            images_root=images_root,
            split_name=args.json_split_name.strip() or DEFAULT_JSON_SPLIT_NAME,
            include_labels=include_labels,
            dedupe_id=dedupe_id,
        )
    else:
        images, collect_stats = _collect_catuxo_images_from_folders(
            cat_root=cat_root,
            splits=splits,
            include_labels=include_labels,
        )

    if args.max_images and int(args.max_images) > 0:
        images = images[: int(args.max_images)]

    print(
        json.dumps(
            {
                "event": "prepare_catuxo_start",
                "cat_root": cat_root.as_posix(),
                "cat_json": cat_json_path.as_posix(),
                "images_root": images_root.as_posix(),
                "mode": mode,
                "output_root": output_root.as_posix(),
                "manifest_path": manifest_path.as_posix(),
                "splits": splits,
                "labels_filter": sorted(include_labels) if include_labels is not None else "all",
                "dedupe_id": dedupe_id,
                "selection_rule": "centered_components",
                "max_instances_per_image": int(max(1, args.max_instances_per_image)),
                "center_fallback_min_area_frac": center_fallback_min_area_frac,
                "num_images_planned": len(images),
                "collection_stats": collect_stats,
                "backend": args.backend,
                "sam2_model_id": args.sam2_model_id,
                "device": str(device),
                "center_box_frac": SAM2_CENTER_BOX_FRAC,
                "mask_dedup_iou_threshold": MASK_DEDUP_IOU_THRESHOLD,

            }
        )
    )

    if not images:
        _write_manifest(manifest_path, [])
        print(
            json.dumps(
                {
                    "manifest_path": str(manifest_path),
                    "num_rows": 0,
                    "backend": args.backend,
                    "sam2_model_id": args.sam2_model_id,

                    "summary": {
                        "images_seen": 0,
                        "images_with_instances": 0,
                        "images_failed_prediction": 0,
                        "images_load_error": 0,
                        "instances_written": 0,
                    },
                    "note": "No input images were collected. Add local image files and rerun.",
                },
                indent=2,
            )
        )
        return

    segmenter = Sam2SmallSegmenter(
        model_id=args.sam2_model_id,
        device=device,
        backend=args.backend,
        ultralytics_weights=args.ultralytics_weights,
    )

    mask_root = output_root / "reference" / "masks"
    debug_root = output_root / "reference" / "debug"
    mask_root.mkdir(parents=True, exist_ok=True)
    if args.save_debug:
        debug_root.mkdir(parents=True, exist_ok=True)

    rows: list[InstanceRow] = []
    summary = {
        "images_seen": 0,
        "images_with_instances": 0,
        "images_failed_prediction": 0,
        "images_load_error": 0,
        "instances_before_center_selection": 0,
        "instances_after_center_selection": 0,
        "images_center_to_largest_fallback": 0,
        "instances_written": 0,
    }
    progress_every = max(1, int(args.progress_every))
    total_images = len(images)
    loop_start = time_module.monotonic()

    for idx_image, image_rec in enumerate(images, start=1):
        split = image_rec.split
        label = image_rec.label
        image_path = image_rec.image_path

        summary["images_seen"] += 1
        try:
            image = np.array(Image.open(image_path).convert("RGB"), dtype=np.uint8)
        except Exception:
            summary["images_load_error"] += 1
            continue

        predicted = segmenter.predict(image_rgb=image, center_box_frac=SAM2_CENTER_BOX_FRAC)
        if predicted is None or not predicted.masks:
            summary["images_failed_prediction"] += 1
            continue

        raw_masks = [m.astype(bool) for m in predicted.masks]
        refined_masks = [_refine_mask(mask) for mask in raw_masks]
        component_masks: list[np.ndarray] = []
        for refined_mask in refined_masks:
            component_masks.extend(_split_connected_components(refined_mask))

        if not component_masks:
            summary["images_failed_prediction"] += 1
            continue

        instance_masks = _deduplicate_masks(component_masks, iou_threshold=MASK_DEDUP_IOU_THRESHOLD)
        if not instance_masks:
            summary["images_failed_prediction"] += 1
            continue

        candidate_masks = list(instance_masks)
        summary["instances_before_center_selection"] += int(len(instance_masks))
        instance_masks = _select_centered_instances(
            instance_masks=candidate_masks,
            width=image.shape[1],
            height=image.shape[0],
            max_instances=max(1, int(args.max_instances_per_image)),
        )

        # Fallback for off-center references:
        # if centered selection is too small (< threshold), use largest component(s) for this image.
        if instance_masks:
            image_area = max(1, int(image.shape[0] * image.shape[1]))
            top_area = max(int(mask.sum()) for mask in instance_masks)
            top_area_frac = float(top_area / image_area)
            if top_area_frac < center_fallback_min_area_frac:
                instance_masks = _select_largest_instances(
                    instance_masks=candidate_masks,
                    max_instances=max(1, int(args.max_instances_per_image)),
                )
                summary["images_center_to_largest_fallback"] += 1

        summary["instances_after_center_selection"] += int(len(instance_masks))
        if not instance_masks:
            summary["images_failed_prediction"] += 1
            continue

        image_id = f"{_slug_token(split)}_{_slug_token(image_rec.item_id)}"
        rel_dir = Path(split) / label
        out_dir = mask_root / rel_dir
        out_dir.mkdir(parents=True, exist_ok=True)

        image_tag = _slug_token(f"{image_rec.item_id}_{image_path.stem}")
        for instance_idx, instance_mask in enumerate(instance_masks):
            mask_name = f"{image_tag}__inst_{instance_idx:04d}.png"
            mask_path = out_dir / mask_name
            Image.fromarray(instance_mask.astype(np.uint8) * 255).save(mask_path)

            sample_id = (
                f"cat_{_slug_token(split)}_{_slug_token(label)}_"
                f"{image_tag}_{instance_idx:04d}"
            )
            rows.append(
                InstanceRow(
                    path=str(mask_path.as_posix()),
                    label=label,
                    image_id=image_id,
                    sample_id=sample_id,
                    domain="reference",
                    rgb_path=str(image_path.as_posix()),
                )
            )
            summary["instances_written"] += 1

        summary["images_with_instances"] += 1

        if args.save_debug:
            debug_dir = debug_root / rel_dir
            debug_dir.mkdir(parents=True, exist_ok=True)
            raw_union = np.any(np.stack(raw_masks, axis=0), axis=0)
            refined_union = np.any(np.stack(instance_masks, axis=0), axis=0)
            panel = _make_debug_panel(image_rgb=image, raw_mask=raw_union, refined_mask=refined_union)
            debug_path = debug_dir / f"{image_tag}__debug.png"
            Image.fromarray(panel).save(debug_path)

        if idx_image % progress_every == 0 or idx_image == total_images:
            elapsed = time_module.monotonic() - loop_start
            rate = idx_image / elapsed if elapsed > 0 else 0.0
            print(
                f"[PROGRESS] {idx_image}/{total_images} | "
                f"elapsed={_format_elapsed(elapsed)} | "
                f"img/s={rate:.3f} | "
                f"with_instances={summary['images_with_instances']} | "
                f"written={summary['instances_written']} | "
                f"fallback={summary['images_center_to_largest_fallback']} | "
                f"fail_pred={summary['images_failed_prediction']} | "
                f"load_err={summary['images_load_error']}"
            )

    _write_manifest(manifest_path, rows)

    print(
        json.dumps(
            {
                "manifest_path": str(manifest_path),
                "num_rows": len(rows),
                "backend": args.backend,
                "sam2_model_id": args.sam2_model_id,

                "summary": summary,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
