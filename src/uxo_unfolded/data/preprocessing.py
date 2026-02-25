"""Mask preprocessing and axial profile extraction from the paper."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from skimage import measure, morphology

from uxo_unfolded.config import PreprocessConfig


@dataclass
class PreprocessedMask:
    profile: np.ndarray
    validity: np.ndarray
    length_diameter: float
    eigen_ratio: float
    front_coverage: float
    back_coverage: float
    valid_bins: int
    length: float
    diameter: float
    is_valid: bool


@dataclass
class PreprocessDebug:
    original_mask: np.ndarray
    largest_component_mask: np.ndarray
    closed_mask: np.ndarray
    aligned_mask: np.ndarray
    oriented_coords: np.ndarray
    profile_raw: np.ndarray


def _largest_component(mask: np.ndarray) -> np.ndarray:
    """Return a boolean mask containing only the largest connected component."""
    labels = measure.label(mask.astype(np.uint8), connectivity=2)
    if labels.max() == 0:
        return np.zeros_like(mask, dtype=bool)

    label_ids, counts = np.unique(labels[labels > 0], return_counts=True)
    largest_id = label_ids[np.argmax(counts)]
    return labels == largest_id


def _extract_profile_from_zy(
    z: np.ndarray,
    y: np.ndarray,
    cfg: PreprocessConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float, float]:
    """Compute the binned radial half-width profile and validity vector from oriented coordinates."""
    n_bins = cfg.profile_bins
    eps = cfg.eps

    z_min = float(np.min(z))
    z_max = float(np.max(z))
    length = z_max - z_min
    if length <= eps:
        zeros = np.zeros(n_bins, dtype=np.float32)
        return zeros, zeros.astype(bool), zeros, 0.0, 0.0, 0.0, 0.0

    z_norm = (z - z_min) / length
    z_norm = np.clip(z_norm, 0.0, 1.0)

    bin_idx = np.minimum((z_norm * n_bins).astype(np.int64), n_bins - 1)
    counts = np.bincount(bin_idx, minlength=n_bins)

    r_raw = np.zeros(n_bins, dtype=np.float32)
    valid_occ = counts >= cfg.min_occupancy
    for k in range(n_bins):
        if not valid_occ[k]:
            continue
        yk = y[bin_idx == k]
        p_low = np.percentile(yk, cfg.percentile_low)
        p_high = np.percentile(yk, cfg.percentile_high)
        r_raw[k] = 0.5 * float(p_high - p_low)

    if np.any(valid_occ):
        diameter = 2.0 * float(np.max(r_raw[valid_occ]))
        median_raw = float(np.median(r_raw[valid_occ]))
    else:
        diameter = 0.0
        median_raw = 0.0

    if diameter > eps:
        profile = (r_raw / diameter).astype(np.float32)
        validity = valid_occ & (r_raw >= cfg.validity_alpha * median_raw)
        length_diameter = length / diameter
    else:
        profile = np.zeros(n_bins, dtype=np.float32)
        validity = np.zeros(n_bins, dtype=bool)
        length_diameter = np.nan

    centers = (np.arange(n_bins, dtype=np.float32) + 0.5) / n_bins
    front_idx = centers <= 0.1
    back_idx = centers >= 0.9

    front_coverage = float(np.mean(validity[front_idx])) if np.any(front_idx) else 0.0
    back_coverage = float(np.mean(validity[back_idx])) if np.any(back_idx) else 0.0

    return (
        profile,
        validity.astype(np.float32),
        r_raw,
        length,
        diameter,
        float(length_diameter),
        float(np.sum(validity)),
    )


def _slope_end_score(profile: np.ndarray) -> tuple[float, float]:
    """Compute mean absolute slope at the front and back ends of a profile."""
    if profile.size < 4:
        return 0.0, 0.0

    n = profile.size
    slopes = np.abs(np.gradient(profile))
    w = max(1, int(0.1 * n))
    front = float(np.mean(slopes[:w]))
    back = float(np.mean(slopes[-w:]))
    return front, back


def _rasterize_oriented(oriented: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Rasterise PCA-oriented point coordinates back into a 2D binary mask."""
    if oriented.size == 0:
        return np.zeros(shape, dtype=bool)

    h, w = shape
    z = oriented[:, 0]
    y = oriented[:, 1]

    z_min, z_max = float(np.min(z)), float(np.max(z))
    y_min, y_max = float(np.min(y)), float(np.max(y))

    z_span = max(z_max - z_min, 1e-6)
    y_span = max(y_max - y_min, 1e-6)

    margin = 2.0
    x = ((z - z_min) / z_span) * max(1.0, (w - 1) - 2 * margin) + margin
    yy = ((y - y_min) / y_span) * max(1.0, (h - 1) - 2 * margin) + margin

    xi = np.clip(np.round(x).astype(np.int64), 0, w - 1)
    yi = np.clip(np.round(yy).astype(np.int64), 0, h - 1)

    out = np.zeros((h, w), dtype=bool)
    out[yi, xi] = True

    out = morphology.dilation(out, footprint=morphology.disk(1))
    out = morphology.closing(out, footprint=morphology.disk(1))
    return out


def _preprocess_mask_impl(
    mask: np.ndarray,
    cfg: PreprocessConfig,
    return_debug: bool,
) -> tuple[PreprocessedMask, PreprocessDebug | None]:
    """Core preprocessing: connected-component filtering, closing, PCA alignment, and profile extraction."""
    mask_bool = mask.astype(bool)
    if mask_bool.ndim != 2:
        raise ValueError(f"Expected a 2D mask, got shape {mask_bool.shape}")

    largest = _largest_component(mask_bool)
    if not np.any(largest):
        zeros = np.zeros(cfg.profile_bins, dtype=np.float32)
        prep = PreprocessedMask(
            profile=zeros,
            validity=zeros,
            length_diameter=np.nan,
            eigen_ratio=1.0,
            front_coverage=0.0,
            back_coverage=0.0,
            valid_bins=0,
            length=0.0,
            diameter=0.0,
            is_valid=False,
        )
        debug = None
        if return_debug:
            debug = PreprocessDebug(
                original_mask=mask_bool,
                largest_component_mask=largest,
                closed_mask=largest,
                aligned_mask=np.zeros_like(mask_bool, dtype=bool),
                oriented_coords=np.zeros((0, 2), dtype=np.float32),
                profile_raw=zeros,
            )
        return prep, debug

    closed = largest
    if cfg.morphology_closing_radius > 0:
        closed = morphology.closing(
            closed,
            footprint=morphology.disk(cfg.morphology_closing_radius),
        )

    ys, xs = np.nonzero(closed)
    coords = np.stack([xs, ys], axis=1).astype(np.float32)

    centroid = coords.mean(axis=0)
    centered = coords - centroid

    cov = centered.T @ centered / max(1, centered.shape[0])
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    eig_ratio = float(eigvals[0] / max(eigvals[1], cfg.eps))
    near_isotropic = eig_ratio < cfg.isotropy_threshold

    if near_isotropic:
        oriented = centered
    else:
        u1 = eigvecs[:, 0]
        u2 = eigvecs[:, 1]

        basis = np.stack([u1, u2], axis=1)
        oriented = centered @ basis

        flipped = oriented.copy()
        flipped[:, 0] *= -1.0

        profile_a, _, _, _, _, _, _ = _extract_profile_from_zy(
            oriented[:, 0],
            oriented[:, 1],
            cfg,
        )
        profile_b, _, _, _, _, _, _ = _extract_profile_from_zy(
            flipped[:, 0],
            flipped[:, 1],
            cfg,
        )

        front_a, back_a = _slope_end_score(profile_a)
        front_b, back_b = _slope_end_score(profile_b)

        score_a = front_a - back_a
        score_b = front_b - back_b
        if score_b > score_a:
            oriented = flipped

    profile, validity, r_raw, length, diameter, length_diameter, valid_bins = _extract_profile_from_zy(
        oriented[:, 0],
        oriented[:, 1],
        cfg,
    )

    centers = (np.arange(cfg.profile_bins, dtype=np.float32) + 0.5) / cfg.profile_bins
    front_mask = centers <= 0.1
    back_mask = centers >= 0.9

    front_coverage = float(np.mean(validity[front_mask])) if np.any(front_mask) else 0.0
    back_coverage = float(np.mean(validity[back_mask])) if np.any(back_mask) else 0.0

    prep = PreprocessedMask(
        profile=profile,
        validity=validity.astype(np.float32),
        length_diameter=length_diameter,
        eigen_ratio=eig_ratio,
        front_coverage=front_coverage,
        back_coverage=back_coverage,
        valid_bins=int(valid_bins),
        length=length,
        diameter=diameter,
        is_valid=bool(valid_bins > 0),
    )

    debug = None
    if return_debug:
        debug = PreprocessDebug(
            original_mask=mask_bool,
            largest_component_mask=largest,
            closed_mask=closed,
            aligned_mask=_rasterize_oriented(oriented, shape=mask_bool.shape),
            oriented_coords=oriented.astype(np.float32),
            profile_raw=r_raw.astype(np.float32),
        )

    return prep, debug


def preprocess_mask(mask: np.ndarray, cfg: PreprocessConfig) -> PreprocessedMask:
    """Apply connected-components, morphology, PCA alignment, and profile extraction."""

    prep, _ = _preprocess_mask_impl(mask=mask, cfg=cfg, return_debug=False)
    return prep


def preprocess_mask_with_debug(mask: np.ndarray, cfg: PreprocessConfig) -> tuple[PreprocessedMask, PreprocessDebug]:
    """Same as `preprocess_mask` but returns intermediate masks for visualization."""

    prep, debug = _preprocess_mask_impl(mask=mask, cfg=cfg, return_debug=True)
    assert debug is not None
    return prep, debug
