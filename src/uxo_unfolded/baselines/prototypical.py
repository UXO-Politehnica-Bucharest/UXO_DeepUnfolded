"""Prototypical network baseline for cross-domain retrieval."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from uxo_unfolded.baselines.common import (
    BaselineImageDataset,
    EmbeddingSet,
    encode_embeddings,
    save_ranked_examples,
    summarize_retrieval,
)
from uxo_unfolded.baselines.models import build_encoder
from uxo_unfolded.utils.io import ensure_dir, load_torch_checkpoint, save_jsonl


@dataclass
class PrototypicalConfig:
    backbone: str = "resnet50"
    pretrained: bool = False
    image_size: int = 224
    embedding_dim: int = 128
    epochs: int = 30
    episodes_per_epoch: int = 120
    val_episodes: int = 40
    n_way: int = 3
    n_support: int = 5
    n_query: int = 5
    prototype_refs_per_class: int = 5
    batch_size_eval: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    early_stopping_patience: int = 8


def _sample_episode(
    dataset: BaselineImageDataset,
    groups: dict[int, list[int]],
    cfg: PrototypicalConfig,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """_sample_episode operation."""
    classes = [c for c, idxs in groups.items() if len(idxs) > 0]
    if not classes:
        return None

    n_way = min(cfg.n_way, len(classes))
    chosen_classes = rng.choice(classes, size=n_way, replace=False)

    support_imgs: list[torch.Tensor] = []
    query_imgs: list[torch.Tensor] = []
    query_targets: list[int] = []

    for local_cls, cls in enumerate(chosen_classes):
        idxs = groups[int(cls)]
        needed = cfg.n_support + cfg.n_query
        replace = len(idxs) < needed
        picks = rng.choice(idxs, size=needed, replace=replace)

        support_idx = picks[: cfg.n_support]
        query_idx = picks[cfg.n_support :]

        for idx in support_idx:
            sample = dataset[int(idx)]
            support_imgs.append(sample["image"])

        for idx in query_idx:
            sample = dataset[int(idx)]
            query_imgs.append(sample["image"])
            query_targets.append(local_cls)

    support = torch.stack(support_imgs, dim=0).to(device)
    query = torch.stack(query_imgs, dim=0).to(device)
    target = torch.tensor(query_targets, dtype=torch.long, device=device)
    return support, query, target


def _episode_loss(
    encoder: torch.nn.Module,
    support: torch.Tensor,
    query: torch.Tensor,
    query_target: torch.Tensor,
    cfg: PrototypicalConfig,
) -> torch.Tensor:
    """_episode_loss operation."""
    n_way = len(torch.unique(query_target))

    support_emb = encoder(support)
    query_emb = encoder(query)

    support_emb = support_emb.view(n_way, cfg.n_support, -1)
    prototypes = support_emb.mean(dim=1)

    distances = torch.cdist(query_emb, prototypes, p=2)
    logits = -distances
    return F.cross_entropy(logits, query_target)


def _build_reference_prototypes(
    reference: EmbeddingSet,
    refs_per_class: int,
    seed: int,
) -> tuple[list[str], np.ndarray, dict[str, list[str]]]:
    """_build_reference_prototypes operation."""
    rng = np.random.default_rng(seed)

    class_to_indices: dict[str, list[int]] = {}
    for i, label in enumerate(reference.labels):
        class_to_indices.setdefault(label, []).append(i)

    classes = sorted(class_to_indices.keys())
    if not classes:
        return [], np.zeros((0, reference.embeddings.shape[1]), dtype=np.float32), {}

    proto_vectors: list[np.ndarray] = []
    selected_ids: dict[str, list[str]] = {}

    for cls in classes:
        idxs = class_to_indices[cls]
        replace = len(idxs) < refs_per_class
        chosen = rng.choice(idxs, size=refs_per_class, replace=replace)
        proto = reference.embeddings[chosen].mean(axis=0)
        proto_vectors.append(proto.astype(np.float32))
        selected_ids[cls] = [reference.sample_ids[int(i)] for i in chosen]

    return classes, np.stack(proto_vectors, axis=0), selected_ids


def _rank_references_via_prototypes(
    query: EmbeddingSet,
    reference: EmbeddingSet,
    class_names: list[str],
    prototypes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """_rank_references_via_prototypes operation."""
    if query.embeddings.shape[0] == 0 or reference.embeddings.shape[0] == 0 or prototypes.shape[0] == 0:
        ranked = np.zeros((query.embeddings.shape[0], reference.embeddings.shape[0]), dtype=np.int64)
        relevance = np.zeros_like(ranked, dtype=bool)
        class_dists = np.zeros((query.embeddings.shape[0], len(class_names)), dtype=np.float32)
        return ranked, relevance, class_dists

    class_to_ref_idx: dict[str, np.ndarray] = {}
    for cls in class_names:
        idx = np.array([i for i, c in enumerate(reference.labels) if c == cls], dtype=np.int64)
        class_to_ref_idx[cls] = idx

    class_dists = np.linalg.norm(query.embeddings[:, None, :] - prototypes[None, :, :], axis=2)

    ranked_idx = np.zeros((query.embeddings.shape[0], reference.embeddings.shape[0]), dtype=np.int64)
    for i in range(query.embeddings.shape[0]):
        class_order = np.argsort(class_dists[i])

        ordered_refs: list[int] = []
        q_emb = query.embeddings[i]
        for cls_idx in class_order:
            cls = class_names[int(cls_idx)]
            ref_indices = class_to_ref_idx.get(cls)
            if ref_indices is None or ref_indices.size == 0:
                continue
            ref_vec = reference.embeddings[ref_indices]
            within = np.linalg.norm(ref_vec - q_emb[None, :], axis=1)
            local_order = ref_indices[np.argsort(within)]
            ordered_refs.extend(local_order.tolist())

        if len(ordered_refs) != reference.embeddings.shape[0]:
            missing = sorted(set(range(reference.embeddings.shape[0])) - set(ordered_refs))
            ordered_refs.extend(missing)

        ranked_idx[i] = np.asarray(ordered_refs, dtype=np.int64)

    ref_labels_arr = np.asarray(reference.labels)
    relevance = np.zeros_like(ranked_idx, dtype=bool)
    for i, label in enumerate(query.labels):
        relevance[i] = ref_labels_arr[ranked_idx[i]] == label

    return ranked_idx, relevance, class_dists


def _classification_from_prototypes(
    query_labels: list[str],
    class_names: list[str],
    class_dists: np.ndarray,
) -> dict[str, float]:
    """_classification_from_prototypes operation."""
    if class_dists.shape[0] == 0 or class_dists.shape[1] == 0:
        return {"ProtoAcc@1": 0.0, "ProtoAcc@3": 0.0}

    class_order = np.argsort(class_dists, axis=1)
    class_names_arr = np.asarray(class_names)

    pred_top1 = class_names_arr[class_order[:, 0]]
    acc1 = float(np.mean(pred_top1 == np.asarray(query_labels)))

    top3 = min(3, class_dists.shape[1])
    acc3_hits = 0
    for i, gt in enumerate(query_labels):
        if gt in class_names_arr[class_order[i, :top3]]:
            acc3_hits += 1
    acc3 = float(acc3_hits / max(1, len(query_labels)))

    return {"ProtoAcc@1": acc1, "ProtoAcc@3": acc3}


def run_prototypical_baseline(
    train_dataset: BaselineImageDataset,
    val_dataset: BaselineImageDataset,
    query_dataset: BaselineImageDataset,
    reference_dataset: BaselineImageDataset,
    device: torch.device,
    output_dir: str | Path,
    seed: int,
    topk: list[int],
    cfg: PrototypicalConfig,
    num_workers: int,
) -> dict[str, Any]:
    """Train/evaluate Prototypical baseline and return retrieval metrics.

    Paper-faithful evaluation protocol:
    - Train encoder on CTX-UXO train split.
    - Build one class prototype from 5 reference instances/class.
    - Rank query by Euclidean distance to class prototypes.
    """

    run_dir = ensure_dir(Path(output_dir) / "prototypical")

    encoder = build_encoder(
        backbone=cfg.backbone,
        embedding_dim=cfg.embedding_dim,
        pretrained=cfg.pretrained,
    ).to(device)

    optimizer = AdamW(
        encoder.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, cfg.epochs))

    train_groups: dict[int, list[int]] = {}
    for i, label_idx in enumerate(train_dataset.label_indices):
        train_groups.setdefault(int(label_idx), []).append(i)

    val_groups: dict[int, list[int]] = {}
    for i, label_idx in enumerate(val_dataset.label_indices):
        val_groups.setdefault(int(label_idx), []).append(i)

    rng = np.random.default_rng(seed)

    best_val = float("inf")
    best_path = run_dir / "best.pt"
    patience = 0
    history: list[dict[str, float | int]] = []

    for epoch in range(1, cfg.epochs + 1):
        encoder.train()
        train_losses: list[float] = []

        for _ in range(cfg.episodes_per_epoch):
            episode = _sample_episode(train_dataset, train_groups, cfg, rng, device)
            if episode is None:
                continue
            support, query, target = episode

            loss = _episode_loss(encoder, support, query, target, cfg)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            train_losses.append(float(loss.item()))

        encoder.eval()
        val_losses: list[float] = []
        with torch.no_grad():
            for _ in range(cfg.val_episodes):
                episode = _sample_episode(val_dataset, val_groups, cfg, rng, device)
                if episode is None:
                    continue
                support, query, target = episode
                loss = _episode_loss(encoder, support, query, target, cfg)
                val_losses.append(float(loss.item()))

        train_loss = float(np.mean(train_losses)) if train_losses else float("inf")
        val_loss = float(np.mean(val_losses)) if val_losses else float("inf")

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "lr": float(optimizer.param_groups[0]["lr"]),
        }
        history.append(row)

        scheduler.step()

        if val_loss < best_val:
            best_val = val_loss
            patience = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": encoder.state_dict(),
                    "config": cfg.__dict__,
                    "best_val": best_val,
                },
                best_path,
            )
        else:
            patience += 1

        print(
            f"[prototypical] epoch={epoch:03d} train={train_loss:.4f} "
            f"val={val_loss:.4f} patience={patience}"
        )

        if patience >= cfg.early_stopping_patience:
            print("[prototypical] early stopping")
            break

    save_jsonl(run_dir / "train_history.jsonl", history)

    ckpt = load_torch_checkpoint(best_path, map_location=device)
    encoder.load_state_dict(ckpt["model_state"])
    encoder.eval()

    query_set = encode_embeddings(
        model=encoder,
        dataset=query_dataset,
        device=device,
        batch_size=cfg.batch_size_eval,
        num_workers=num_workers,
        normalize=False,
        seed=seed + 101,
    )
    ref_set = encode_embeddings(
        model=encoder,
        dataset=reference_dataset,
        device=device,
        batch_size=cfg.batch_size_eval,
        num_workers=num_workers,
        normalize=False,
        seed=seed + 103,
    )

    class_names, prototypes, prototype_refs = _build_reference_prototypes(
        reference=ref_set,
        refs_per_class=cfg.prototype_refs_per_class,
        seed=seed + 1009,
    )

    ranked_idx, relevance, class_dists = _rank_references_via_prototypes(
        query=query_set,
        reference=ref_set,
        class_names=class_names,
        prototypes=prototypes,
    )

    summary = summarize_retrieval(
        query=query_set,
        reference=ref_set,
        ranked_idx=ranked_idx,
        relevance=relevance,
        topk=topk,
    )

    class_metrics = _classification_from_prototypes(
        query_labels=query_set.labels,
        class_names=class_names,
        class_dists=class_dists,
    )
    summary.metrics.update(class_metrics)

    save_ranked_examples(
        path=run_dir / "retrieval_examples.json",
        query=query_set,
        reference=ref_set,
        ranked_idx=ranked_idx,
        topk=5,
    )

    return {
        "metrics": summary.metrics,
        "per_class": summary.per_class,
        "num_queries": summary.num_queries,
        "num_references": summary.num_references,
        "prototype_refs_per_class": cfg.prototype_refs_per_class,
        "prototype_reference_ids": prototype_refs,
        "checkpoint": str(best_path),
        "history_path": str(run_dir / "train_history.jsonl"),
    }
