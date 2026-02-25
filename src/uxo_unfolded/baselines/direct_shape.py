"""Direct shape matching baseline with Procrustes contour distance."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from skimage import measure
from tqdm import tqdm

from uxo_unfolded.evaluation.metrics import domain_separation_score, summarize_retrieval_metrics


@dataclass
class ShapeSet:
    points: list[np.ndarray]
    labels: list[str]
    sample_ids: list[str]


def _longest_contour(mask: np.ndarray) -> np.ndarray | None:
    """_longest_contour operation."""
    contours = measure.find_contours(mask.astype(np.float32), level=0.5)
    if not contours:
        return None

    contour = max(contours, key=lambda c: c.shape[0])
    if contour.shape[0] < 8:
        return None

    return np.stack([contour[:, 1], contour[:, 0]], axis=1).astype(np.float32)


def _resample_curve(points: np.ndarray, n_points: int) -> np.ndarray:
    """_resample_curve operation."""
    if points.shape[0] < 2:
        return points

    closed = np.vstack([points, points[0]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    total = arc[-1]

    if total <= 1e-8:
        return np.repeat(points[:1], n_points, axis=0)

    targets = np.linspace(0.0, total, n_points, endpoint=False)
    x = np.interp(targets, arc, closed[:, 0])
    y = np.interp(targets, arc, closed[:, 1])
    return np.stack([x, y], axis=1).astype(np.float32)


def _normalize_shape(points: np.ndarray) -> np.ndarray | None:
    """_normalize_shape operation."""
    centered = points - points.mean(axis=0, keepdims=True)
    norm = float(np.linalg.norm(centered))
    if norm <= 1e-8:
        return None
    return (centered / norm).astype(np.float32)


def _procrustes_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Return Procrustes distance between shapes `a` and `b` (same number of points)."""

    def align(target: np.ndarray, source: np.ndarray) -> float:
        """align operation."""
        m = source.T @ target
        u, _, vt = np.linalg.svd(m, full_matrices=False)
        r = u @ vt
        aligned = source @ r
        return float(np.mean(np.sum((target - aligned) ** 2, axis=1)))

    d1 = align(a, b)

    b_reflect = b.copy()
    b_reflect[:, 0] *= -1.0
    d2 = align(a, b_reflect)
    return min(d1, d2)


def _extract_shapes(dataset, n_points: int) -> ShapeSet:
    """_extract_shapes operation."""
    shapes: list[np.ndarray] = []
    labels: list[str] = []
    sample_ids: list[str] = []

    for i in range(len(dataset)):
        sample = dataset[i]
        mask = np.asarray(sample["mask"], dtype=np.bool_)

        contour = _longest_contour(mask)
        if contour is None:
            continue

        contour = _resample_curve(contour, n_points=n_points)
        contour = _normalize_shape(contour)
        if contour is None:
            continue

        shapes.append(contour)
        labels.append(str(sample["label"]))
        sample_ids.append(str(sample.get("sample_id", sample.get("image_id", i))))

    return ShapeSet(points=shapes, labels=labels, sample_ids=sample_ids)


def prepare_shape_set(dataset, n_points: int = 256) -> ShapeSet:
    """Public helper for latency/analysis scripts."""

    return _extract_shapes(dataset=dataset, n_points=n_points)


def rank_single_query_shape(query_shape: np.ndarray, reference: ShapeSet) -> np.ndarray:
    """Rank references for one preprocessed query contour."""

    if len(reference.points) == 0:
        return np.zeros((0,), dtype=np.int64)

    dists = np.array([_procrustes_distance(query_shape, ref) for ref in reference.points], dtype=np.float32)
    return np.argsort(dists)


def evaluate_direct_shape_matching(
    query_dataset,
    reference_dataset,
    topk: list[int],
    n_points: int = 256,
) -> dict[str, Any]:
    """Run direct shape matching retrieval baseline."""

    query_shapes = _extract_shapes(query_dataset, n_points=n_points)
    ref_shapes = _extract_shapes(reference_dataset, n_points=n_points)

    q = len(query_shapes.points)
    r = len(ref_shapes.points)
    if q == 0 or r == 0:
        metrics = {f"R@{k}": 0.0 for k in topk}
        metrics.update({"MRR": 0.0, "NDCG@10": 0.0, "DSS": 0.0})
        return {
            "metrics": metrics,
            "per_class": {},
            "num_queries": q,
            "num_references": r,
            "ranked_indices": np.zeros((0, 0), dtype=np.int64),
            "query_labels": [],
            "reference_labels": [],
            "query_ids": [],
            "reference_ids": [],
        }

    distances = np.zeros((q, r), dtype=np.float32)
    for i, q_shape in enumerate(tqdm(query_shapes.points, desc="direct-shape", leave=False)):
        for j, r_shape in enumerate(ref_shapes.points):
            distances[i, j] = _procrustes_distance(q_shape, r_shape)

    ranked_idx = np.argsort(distances, axis=1)

    ref_labels_arr = np.asarray(ref_shapes.labels)
    relevance = np.zeros_like(ranked_idx, dtype=bool)
    for i, label in enumerate(query_shapes.labels):
        relevance[i] = ref_labels_arr[ranked_idx[i]] == label

    metrics = summarize_retrieval_metrics(relevance, topk=topk)

    query_vec = np.stack([x.reshape(-1) for x in query_shapes.points], axis=0)
    ref_vec = np.stack([x.reshape(-1) for x in ref_shapes.points], axis=0)
    metrics["DSS"] = domain_separation_score(
        field_embeddings=query_vec,
        field_labels=query_shapes.labels,
        ref_embeddings=ref_vec,
        ref_labels=ref_shapes.labels,
    )

    per_class: dict[str, dict[str, float]] = {}
    for cls in sorted(set(query_shapes.labels)):
        idx = [i for i, c in enumerate(query_shapes.labels) if c == cls]
        rel_cls = relevance[idx]
        per_class[cls] = {
            f"R@{k}": float(np.mean(np.any(rel_cls[:, :k], axis=1))) for k in topk
        }

    return {
        "metrics": metrics,
        "per_class": per_class,
        "num_queries": q,
        "num_references": r,
        "ranked_indices": ranked_idx,
        "query_labels": query_shapes.labels,
        "reference_labels": ref_shapes.labels,
        "query_ids": query_shapes.sample_ids,
        "reference_ids": ref_shapes.sample_ids,
    }
