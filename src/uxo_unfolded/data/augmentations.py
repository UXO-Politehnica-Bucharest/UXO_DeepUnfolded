"""Mask-level augmentations used for consistency training."""

from __future__ import annotations

import numpy as np
from skimage import morphology

from uxo_unfolded.config import AugmentationConfig


def _truncate(mask: np.ndarray, rng: np.random.Generator, min_frac: float, max_frac: float) -> np.ndarray:
    """Truncate a binary mask along its longest axis by a random fraction."""
    if not np.any(mask):
        return mask

    ys, xs = np.nonzero(mask)
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())

    h = y1 - y0 + 1
    w = x1 - x0 + 1

    axis = 1 if w >= h else 0
    length = w if axis == 1 else h
    cut = int(length * rng.uniform(min_frac, max_frac))
    if cut <= 0:
        return mask

    out = mask.copy()
    from_start = bool(rng.integers(0, 2))

    if axis == 1:
        if from_start:
            out[:, x0 : x0 + cut] = False
        else:
            out[:, x1 - cut + 1 : x1 + 1] = False
    else:
        if from_start:
            out[y0 : y0 + cut, :] = False
        else:
            out[y1 - cut + 1 : y1 + 1, :] = False
    return out


def _morph(mask: np.ndarray, rng: np.random.Generator, kernels: list[int]) -> np.ndarray:
    """Apply random erosion or dilation with a randomly chosen kernel size."""
    if not kernels:
        return mask

    k = int(kernels[rng.integers(0, len(kernels))])
    footprint = morphology.disk(max(1, k // 2))
    op = int(rng.integers(0, 3))

    if op == 0:
        return morphology.erosion(mask, footprint=footprint)
    if op == 1:
        return morphology.dilation(mask, footprint=footprint)
    return mask


def _boundary_noise(mask: np.ndarray, rng: np.random.Generator, sigma: float) -> np.ndarray:
    """Add Gaussian noise to mask boundaries to simulate segmentation imprecision."""
    if sigma <= 0.0:
        return mask

    noisy = mask.astype(np.float32) + rng.normal(0.0, sigma, size=mask.shape).astype(np.float32)
    return noisy > 0.5


def augment_mask(mask: np.ndarray, cfg: AugmentationConfig, seed: int | None = None) -> np.ndarray:
    """Apply truncation, morphology, and boundary noise before profile extraction."""

    rng = np.random.default_rng(seed)
    out = mask.astype(bool)

    out = _truncate(
        out,
        rng,
        min_frac=cfg.truncation_min_frac,
        max_frac=cfg.truncation_max_frac,
    )
    out = _morph(out, rng, cfg.morphology_kernels)
    out = _boundary_noise(out, rng, cfg.boundary_noise_sigma)

    return out.astype(bool)
