"""Dataset wrappers for real manifests and synthetic quickstart data."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from uxo_unfolded.config import DataConfig
from uxo_unfolded.data.synthetic import build_synthetic_splits
from uxo_unfolded.utils.seed import seed_worker


@dataclass
class MaskRecord:
    path: str
    label: str
    image_id: str
    sample_id: str
    domain: str
    rgb_path: str | None = None


class MaskManifestDataset(Dataset):
    """Load binary masks from a CSV manifest.

    Manifest columns:
    - `path`: mask path relative to `root`
    - `label`: class label
    - `image_id`: source image identifier (for split hygiene)
    - `sample_id` (optional): stable sample key
    - `domain` (optional): field/reference
    """

    def __init__(self, manifest_path: str | Path, root: str | Path = ".") -> None:
        """Initialize the instance."""
        self.root = Path(root)
        self.manifest_path = Path(manifest_path)
        if not self.manifest_path.is_absolute():
            self.manifest_path = self.root / self.manifest_path

        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Manifest not found: {self.manifest_path}")

        self.records: list[MaskRecord] = []
        with self.manifest_path.open("r", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            required = {"path", "label", "image_id"}
            missing = required - set(reader.fieldnames or [])
            if missing:
                raise ValueError(
                    f"Manifest {self.manifest_path} is missing required columns: {sorted(missing)}"
                )

            for idx, row in enumerate(reader):
                sample_id = row.get("sample_id") or f"{self.manifest_path.stem}_{idx}"
                domain = row.get("domain") or self.manifest_path.stem
                rgb_path = row.get("rgb_path")
                self.records.append(
                    MaskRecord(
                        path=row["path"],
                        label=row["label"],
                        image_id=row["image_id"],
                        sample_id=sample_id,
                        domain=domain,
                        rgb_path=rgb_path if rgb_path else None,
                    )
                )

    def __len__(self) -> int:
        """Return the number of items."""
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, object]:
        """Return one item by index."""
        rec = self.records[idx]
        mask_path = Path(rec.path)
        if not mask_path.is_absolute():
            mask_path = self.root / mask_path

        if not mask_path.exists():
            raise FileNotFoundError(f"Mask not found: {mask_path}")

        with Image.open(mask_path) as img:
            arr = np.array(img.convert("L"), dtype=np.uint8)

        mask = arr > 0
        rgb = None
        if rec.rgb_path:
            rgb_path = Path(rec.rgb_path)
            if not rgb_path.is_absolute():
                rgb_path = self.root / rgb_path
            if rgb_path.exists():
                with Image.open(rgb_path) as img:
                    rgb = np.array(img.convert("RGB"), dtype=np.uint8)

        return {
            "mask": mask,
            "rgb": rgb,
            "label": rec.label,
            "image_id": rec.image_id,
            "sample_id": rec.sample_id,
            "domain": rec.domain,
        }


def identity_collate(batch: list[dict[str, object]]) -> list[dict[str, object]]:
    """Pass-through collate that returns the batch as a list of dicts."""
    return batch


def build_datasets(data_cfg: DataConfig, seed: int) -> dict[str, Dataset]:
    """Build train/val/test/reference dataset splits from config."""
    if data_cfg.synthetic.enabled:
        return build_synthetic_splits(
            seed=seed,
            image_size=data_cfg.synthetic.image_size,
            train_per_class=data_cfg.synthetic.train_per_class,
            val_per_class=data_cfg.synthetic.val_per_class,
            test_per_class=data_cfg.synthetic.test_per_class,
            reference_per_class=data_cfg.synthetic.reference_per_class,
        )

    root = Path(data_cfg.manifests_root)
    return {
        "field_train": MaskManifestDataset(data_cfg.field_train_manifest, root=root),
        "field_val": MaskManifestDataset(data_cfg.field_val_manifest, root=root),
        "field_test": MaskManifestDataset(data_cfg.field_test_manifest, root=root),
        "reference": MaskManifestDataset(data_cfg.reference_manifest, root=root),
    }


def make_loader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    seed: int,
) -> DataLoader:
    """Create a DataLoader with deterministic seeding and identity collation."""
    generator = np.random.default_rng(seed)
    torch_seed = int(generator.integers(0, 2**31 - 1))

    import torch

    g = torch.Generator()
    g.manual_seed(torch_seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=identity_collate,
        worker_init_fn=seed_worker,
        generator=g,
        drop_last=False,
    )
