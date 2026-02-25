"""Synthetic mask generator for quickstart and sanity checks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from skimage import morphology, transform
from torch.utils.data import Dataset


SYNTHETIC_CLASSES = ("projectile", "mortar_bomb", "grenade")


@dataclass
class SyntheticDatasetSpec:
    split: str
    domain: str
    per_class: int
    image_size: int
    seed: int
    degraded: bool


class SyntheticMaskDataset(Dataset):
    """Generate 2D binary masks that mimic the paper's three coarse UXO classes."""

    def __init__(self, spec: SyntheticDatasetSpec):
        """Initialize the instance."""
        self.spec = spec
        self.records: list[tuple[str, int]] = []
        for class_name in SYNTHETIC_CLASSES:
            for i in range(spec.per_class):
                self.records.append((class_name, i))

    def __len__(self) -> int:
        """Return the number of items."""
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, object]:
        """Return one item by index."""
        label, sample_idx = self.records[idx]
        rng_seed = self.spec.seed + idx * 10007 + sample_idx * 97
        rng = np.random.default_rng(rng_seed)

        mask = _generate_mask(
            label=label,
            image_size=self.spec.image_size,
            degraded=self.spec.degraded,
            rng=rng,
        )

        return {
            "mask": mask.astype(np.bool_),
            "label": label,
            "image_id": f"{self.spec.split}_{label}_{sample_idx}",
            "sample_id": f"{self.spec.domain}_{self.spec.split}_{idx}",
            "domain": self.spec.domain,
        }


def _base_profile(label: str, n: int, rng: np.random.Generator) -> np.ndarray:
    """Generate a class-specific 1D radial profile with random jitter."""
    z = np.linspace(0.0, 1.0, n, dtype=np.float32)

    if label == "projectile":
        sinus = np.clip(np.sin(np.pi * z), 0.0, None)
        profile = 0.16 + 0.45 * np.power(sinus, 1.6)
        profile *= np.clip(1.2 - 0.8 * z, 0.15, None)
    elif label == "mortar_bomb":
        bulb = np.exp(-((z - 0.35) / 0.23) ** 2)
        tail = 0.25 + 0.25 * np.exp(-((z - 0.85) / 0.12) ** 2)
        fins = 0.06 * np.sin(20 * np.pi * z) * (z > 0.75)
        profile = 0.12 + 0.48 * bulb + tail + fins
    elif label == "grenade":
        core = 0.18 + 0.5 * np.sqrt(np.clip(1.0 - (2.0 * z - 1.0) ** 2, 0.0, 1.0))
        ribs = 0.05 * np.sin(14 * np.pi * z)
        profile = core + ribs
    else:
        raise ValueError(f"Unknown synthetic class: {label}")

    jitter = rng.normal(0.0, 0.015, size=n)
    profile = profile + jitter
    profile = np.nan_to_num(profile, nan=0.05, posinf=1.0, neginf=0.05)
    profile = np.clip(profile, 0.05, 1.0)
    return profile.astype(np.float32)


def _draw_profile(profile: np.ndarray, image_size: int, rng: np.random.Generator) -> np.ndarray:
    """Rasterise a 1D radial profile into a 2D binary mask with random rotation."""
    canvas = np.zeros((image_size, image_size), dtype=np.bool_)
    x0 = int(0.15 * image_size)
    x1 = int(0.85 * image_size)
    xs = np.linspace(x0, x1, profile.size)

    cy = int(0.5 * image_size + rng.normal(0.0, 2.0))
    max_radius = int(0.18 * image_size)

    for x, p in zip(xs, profile):
        xi = int(np.clip(round(x), 0, image_size - 1))
        p_safe = float(np.nan_to_num(p, nan=0.05, posinf=1.0, neginf=0.05))
        radius = int(np.clip(round(p_safe * max_radius), 1, image_size // 3))
        y0 = max(0, cy - radius)
        y1 = min(image_size, cy + radius + 1)
        canvas[y0:y1, xi] = True

    canvas = morphology.dilation(canvas, footprint=morphology.disk(1))
    canvas = morphology.closing(canvas, footprint=morphology.disk(2))
    canvas = ndi.binary_fill_holes(canvas)

    angle = float(rng.uniform(-22.0, 22.0))
    rotated = transform.rotate(
        canvas.astype(np.float32),
        angle=angle,
        order=0,
        mode="constant",
        preserve_range=True,
    )
    return rotated > 0.5


def _degrade(mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Simulate field degradation by adding rectangular occlusions, truncation, and noise."""
    out = mask.copy()
    h, w = out.shape

    for _ in range(rng.integers(1, 3)):
        y = int(rng.integers(0, h))
        x = int(rng.integers(0, w))
        rh = int(rng.integers(max(4, h // 12), max(8, h // 6)))
        rw = int(rng.integers(max(4, w // 12), max(8, w // 6)))
        out[max(0, y - rh) : min(h, y + rh), max(0, x - rw) : min(w, x + rw)] = False

    if rng.random() < 0.6:
        frac = float(rng.uniform(0.08, 0.25))
        cut = int(w * frac)
        if rng.random() < 0.5:
            out[:, :cut] = False
        else:
            out[:, w - cut :] = False

    out = morphology.closing(out, footprint=morphology.disk(1))
    noisy = out.astype(np.float32) + rng.normal(0.0, 0.05, size=out.shape)
    out = noisy > 0.5

    labels = ndi.label(out)[0]
    if labels.max() > 0:
        comp_ids, counts = np.unique(labels[labels > 0], return_counts=True)
        keep = comp_ids[np.argmax(counts)]
        out = labels == keep

    return out


def _generate_mask(label: str, image_size: int, degraded: bool, rng: np.random.Generator) -> np.ndarray:
    """Generate a synthetic binary mask for the given UXO class."""
    profile = _base_profile(label, n=64, rng=rng)
    mask = _draw_profile(profile, image_size=image_size, rng=rng)
    if degraded:
        mask = _degrade(mask, rng)
    return mask


def build_synthetic_splits(
    seed: int,
    image_size: int,
    train_per_class: int,
    val_per_class: int,
    test_per_class: int,
    reference_per_class: int,
) -> dict[str, Dataset]:
    """Create train/val/test field splits and clean reference split."""

    return {
        "field_train": SyntheticMaskDataset(
            SyntheticDatasetSpec(
                split="train",
                domain="field",
                per_class=train_per_class,
                image_size=image_size,
                seed=seed + 11,
                degraded=True,
            )
        ),
        "field_val": SyntheticMaskDataset(
            SyntheticDatasetSpec(
                split="val",
                domain="field",
                per_class=val_per_class,
                image_size=image_size,
                seed=seed + 23,
                degraded=True,
            )
        ),
        "field_test": SyntheticMaskDataset(
            SyntheticDatasetSpec(
                split="test",
                domain="field",
                per_class=test_per_class,
                image_size=image_size,
                seed=seed + 37,
                degraded=True,
            )
        ),
        "reference": SyntheticMaskDataset(
            SyntheticDatasetSpec(
                split="reference",
                domain="reference",
                per_class=reference_per_class,
                image_size=image_size,
                seed=seed + 41,
                degraded=False,
            )
        ),
    }
