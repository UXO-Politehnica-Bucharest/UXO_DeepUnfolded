"""Shared utilities for baseline training and retrieval evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset

from uxo_unfolded.evaluation.metrics import domain_separation_score, summarize_retrieval_metrics
from uxo_unfolded.utils.seed import seed_worker


@dataclass
class EmbeddingSet:
    embeddings: np.ndarray
    labels: list[str]
    sample_ids: list[str]


@dataclass
class RetrievalResult:
    metrics: dict[str, float]
    per_class: dict[str, dict[str, float]]
    num_queries: int
    num_references: int


def _extract_metadata(dataset: Dataset) -> tuple[list[str], list[str]]:
    """_extract_metadata operation."""
    if isinstance(dataset, Subset):
        base_labels, base_ids = _extract_metadata(dataset.dataset)
        labels = [base_labels[i] for i in dataset.indices]
        sample_ids = [base_ids[i] for i in dataset.indices]
        return labels, sample_ids

    records = getattr(dataset, "records", None)
    if records is not None and len(records) > 0:
        first = records[0]
        if hasattr(first, "label"):
            labels = [str(rec.label) for rec in records]
            sample_ids = [str(getattr(rec, "sample_id", i)) for i, rec in enumerate(records)]
            return labels, sample_ids
        if isinstance(first, tuple) and len(first) >= 1:
            labels = [str(rec[0]) for rec in records]
            sample_ids = [f"{i}" for i in range(len(records))]
            return labels, sample_ids

    labels: list[str] = []
    sample_ids: list[str] = []
    for i in range(len(dataset)):
        sample = dataset[i]
        labels.append(str(sample["label"]))
        sample_ids.append(str(sample.get("sample_id", sample.get("image_id", i))))
    return labels, sample_ids


class BaselineImageDataset(Dataset):
    """Adapt mask/RGB samples to image tensors for baseline networks."""

    def __init__(
        self,
        base_dataset: Dataset,
        image_size: int,
        label_to_idx: dict[str, int],
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        """Initialize the instance."""
        self.base_dataset = base_dataset
        self.image_size = int(image_size)
        self.label_to_idx = dict(label_to_idx)
        self.augment = augment
        self.rng = np.random.default_rng(seed)

        self.labels, self.sample_ids = _extract_metadata(base_dataset)
        self.label_indices = [self.label_to_idx[label] for label in self.labels]

    def __len__(self) -> int:
        """Return the number of items."""
        return len(self.base_dataset)

    def _prepare_image(self, sample: dict[str, Any]) -> torch.Tensor:
        """_prepare_image operation."""
        mask = np.asarray(sample["mask"], dtype=np.bool_)
        rgb = sample.get("rgb")

        if rgb is None:
            sample_id = str(sample.get("sample_id", sample.get("image_id", "unknown")))
            raise ValueError(
                f"Missing RGB input for baseline sample '{sample_id}'. "
                "RGB baselines require valid `rgb_path`; binary-mask fallback is disabled."
            )

        image = np.asarray(rgb, dtype=np.uint8)
        if image.ndim == 2:
            image = np.stack([image, image, image], axis=2)
        if image.shape[2] == 1:
            image = np.repeat(image, 3, axis=2)
        if image.shape[:2] == mask.shape:
            image = image.copy()
            image[~mask] = 0

        pil = Image.fromarray(image)
        pil = pil.resize((self.image_size, self.image_size), resample=Image.BILINEAR)

        arr = np.asarray(pil, dtype=np.float32) / 255.0
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=2)

        if self.augment and self.rng.random() < 0.5:
            arr = arr[:, ::-1, :]

        tensor = torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1)
        return tensor

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Return one item by index."""
        sample = self.base_dataset[idx]
        label = str(sample["label"])
        return {
            "image": self._prepare_image(sample),
            "label": label,
            "label_idx": self.label_to_idx[label],
            "sample_id": str(sample.get("sample_id", sample.get("image_id", idx))),
        }


def make_baseline_loader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    seed: int,
) -> DataLoader:
    """make_baseline_loader operation."""
    generator = np.random.default_rng(seed)
    torch_seed = int(generator.integers(0, 2**31 - 1))

    g = torch.Generator()
    g.manual_seed(torch_seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        worker_init_fn=seed_worker,
        generator=g,
        drop_last=False,
    )


def build_label_mapping(datasets: list[Dataset]) -> dict[str, int]:
    """build_label_mapping operation."""
    labels: set[str] = set()
    for dataset in datasets:
        ds_labels, _ = _extract_metadata(dataset)
        labels.update(ds_labels)
    ordered = sorted(labels)
    return {label: i for i, label in enumerate(ordered)}


def class_groups(label_indices: list[int]) -> dict[int, list[int]]:
    """class_groups operation."""
    groups: dict[int, list[int]] = {}
    for idx, label in enumerate(label_indices):
        groups.setdefault(int(label), []).append(idx)
    return groups


def subset_dataset(dataset: Dataset, max_items: int | None, seed: int) -> Dataset:
    """subset_dataset operation."""
    if max_items is None or max_items <= 0 or len(dataset) <= max_items:
        return dataset

    rng = np.random.default_rng(seed)
    indices = rng.choice(len(dataset), size=max_items, replace=False)
    return Subset(dataset, indices.tolist())


def encode_embeddings(
    model: torch.nn.Module,
    dataset: BaselineImageDataset,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    normalize: bool,
    seed: int,
) -> EmbeddingSet:
    """encode_embeddings operation."""
    loader = make_baseline_loader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        seed=seed,
    )

    embeddings: list[np.ndarray] = []
    labels: list[str] = []
    sample_ids: list[str] = []

    model.eval()
    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            emb = model(images)
            if normalize:
                emb = F.normalize(emb, p=2, dim=1)

            embeddings.append(emb.cpu().numpy().astype(np.float32))
            labels.extend([str(x) for x in batch["label"]])
            sample_ids.extend([str(x) for x in batch["sample_id"]])

    if embeddings:
        merged = np.concatenate(embeddings, axis=0)
    else:
        merged = np.zeros((0, 0), dtype=np.float32)

    return EmbeddingSet(embeddings=merged, labels=labels, sample_ids=sample_ids)


def rank_embeddings(
    query_embeddings: np.ndarray,
    ref_embeddings: np.ndarray,
    query_labels: list[str],
    ref_labels: list[str],
    metric: str,
) -> tuple[np.ndarray, np.ndarray]:
    """rank_embeddings operation."""
    if metric not in {"l2", "cosine"}:
        raise ValueError(f"Unsupported metric: {metric}")

    if query_embeddings.shape[0] == 0 or ref_embeddings.shape[0] == 0:
        ranked_idx = np.zeros((query_embeddings.shape[0], ref_embeddings.shape[0]), dtype=np.int64)
        relevance = np.zeros_like(ranked_idx, dtype=bool)
        return ranked_idx, relevance

    if query_embeddings.shape[1] != ref_embeddings.shape[1]:
        raise ValueError(
            "Embedding dimension mismatch for retrieval: "
            f"{query_embeddings.shape[1]} vs {ref_embeddings.shape[1]}"
        )

    if metric == "l2":
        scores = np.linalg.norm(query_embeddings[:, None, :] - ref_embeddings[None, :, :], axis=2)
        ranked_idx = np.argsort(scores, axis=1)
    else:
        q = query_embeddings / np.clip(np.linalg.norm(query_embeddings, axis=1, keepdims=True), 1e-8, None)
        r = ref_embeddings / np.clip(np.linalg.norm(ref_embeddings, axis=1, keepdims=True), 1e-8, None)
        scores = q @ r.T
        ranked_idx = np.argsort(-scores, axis=1)

    ref_labels_arr = np.asarray(ref_labels)
    relevance = np.zeros_like(ranked_idx, dtype=bool)
    for i, label in enumerate(query_labels):
        relevance[i] = ref_labels_arr[ranked_idx[i]] == label

    return ranked_idx, relevance


def summarize_retrieval(
    query: EmbeddingSet,
    reference: EmbeddingSet,
    ranked_idx: np.ndarray,
    relevance: np.ndarray,
    topk: list[int],
) -> RetrievalResult:
    """summarize_retrieval operation."""
    metrics = summarize_retrieval_metrics(relevance, topk=topk)
    metrics["DSS"] = domain_separation_score(
        field_embeddings=query.embeddings,
        field_labels=query.labels,
        ref_embeddings=reference.embeddings,
        ref_labels=reference.labels,
    )

    per_class: dict[str, dict[str, float]] = {}
    for cls in sorted(set(query.labels)):
        cls_idx = [i for i, c in enumerate(query.labels) if c == cls]
        if not cls_idx:
            continue
        rel_cls = relevance[cls_idx]
        per_class[cls] = {
            f"R@{k}": float(np.mean(np.any(rel_cls[:, :k], axis=1))) for k in topk
        }

    return RetrievalResult(
        metrics=metrics,
        per_class=per_class,
        num_queries=int(ranked_idx.shape[0]),
        num_references=int(ranked_idx.shape[1]) if ranked_idx.ndim == 2 else 0,
    )


def save_ranked_examples(
    path: str | Path,
    query: EmbeddingSet,
    reference: EmbeddingSet,
    ranked_idx: np.ndarray,
    topk: int = 5,
) -> dict[str, Any]:
    """save_ranked_examples operation."""
    topk = min(topk, ranked_idx.shape[1]) if ranked_idx.size else 0
    rows = []
    for i in range(ranked_idx.shape[0]):
        rows.append(
            {
                "query_id": query.sample_ids[i],
                "query_label": query.labels[i],
                "top_matches": [
                    {
                        "reference_id": reference.sample_ids[j],
                        "reference_label": reference.labels[j],
                    }
                    for j in ranked_idx[i, :topk]
                ],
            }
        )

    payload = {"results": rows}
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)

    import json

    with output.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    return payload
