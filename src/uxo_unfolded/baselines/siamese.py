"""Siamese baseline with contrastive loss."""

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
    encode_embeddings,
    rank_embeddings,
    save_ranked_examples,
    summarize_retrieval,
)
from uxo_unfolded.baselines.models import build_encoder
from uxo_unfolded.utils.io import ensure_dir, load_torch_checkpoint, save_jsonl


@dataclass
class SiameseConfig:
    backbone: str = "resnet50"
    pretrained: bool = False
    image_size: int = 224
    embedding_dim: int = 128
    epochs: int = 30
    steps_per_epoch: int = 200
    val_steps: int = 60
    pair_batch_size: int = 64
    margin: float = 1.0
    batch_size_eval: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    early_stopping_patience: int = 8


def _sample_pairs(
    dataset: BaselineImageDataset,
    groups: dict[int, list[int]],
    pair_batch_size: int,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """_sample_pairs operation."""
    labels = list(groups.keys())
    if not labels:
        return None

    positive_classes = [c for c, idxs in groups.items() if len(idxs) >= 2]

    a_imgs: list[torch.Tensor] = []
    b_imgs: list[torch.Tensor] = []
    targets: list[float] = []

    for i in range(pair_batch_size):
        use_positive = (i % 2 == 0 and len(positive_classes) > 0) or len(labels) == 1

        if use_positive:
            cls = int(rng.choice(positive_classes if positive_classes else labels))
            idxs = groups[cls]
            replace = len(idxs) < 2
            a_idx, b_idx = rng.choice(idxs, size=2, replace=replace)
            target = 1.0
        else:
            c1, c2 = rng.choice(labels, size=2, replace=False)
            a_idx = int(rng.choice(groups[int(c1)]))
            b_idx = int(rng.choice(groups[int(c2)]))
            target = 0.0

        a_imgs.append(dataset[int(a_idx)]["image"])
        b_imgs.append(dataset[int(b_idx)]["image"])
        targets.append(target)

    a = torch.stack(a_imgs, dim=0).to(device)
    b = torch.stack(b_imgs, dim=0).to(device)
    y = torch.tensor(targets, dtype=torch.float32, device=device)
    return a, b, y


def _contrastive_loss(
    encoder: torch.nn.Module,
    anchor: torch.Tensor,
    other: torch.Tensor,
    target: torch.Tensor,
    margin: float,
) -> torch.Tensor:
    """_contrastive_loss operation."""
    z1 = encoder(anchor)
    z2 = encoder(other)

    dist = torch.norm(z1 - z2, p=2, dim=1)
    pos = target * (dist**2)
    neg = (1.0 - target) * (F.relu(margin - dist) ** 2)
    return torch.mean(pos + neg)


def run_siamese_baseline(
    train_dataset: BaselineImageDataset,
    val_dataset: BaselineImageDataset,
    query_dataset: BaselineImageDataset,
    reference_dataset: BaselineImageDataset,
    device: torch.device,
    output_dir: str | Path,
    seed: int,
    topk: list[int],
    cfg: SiameseConfig,
    num_workers: int,
) -> dict[str, Any]:
    """Train/evaluate Siamese baseline and return retrieval metrics."""

    run_dir = ensure_dir(Path(output_dir) / "siamese")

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

        for _ in range(cfg.steps_per_epoch):
            pairs = _sample_pairs(train_dataset, train_groups, cfg.pair_batch_size, rng, device)
            if pairs is None:
                continue
            anchor, other, target = pairs

            loss = _contrastive_loss(encoder, anchor, other, target, margin=cfg.margin)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            train_losses.append(float(loss.item()))

        encoder.eval()
        val_losses: list[float] = []
        with torch.no_grad():
            for _ in range(cfg.val_steps):
                pairs = _sample_pairs(val_dataset, val_groups, cfg.pair_batch_size, rng, device)
                if pairs is None:
                    continue
                anchor, other, target = pairs
                loss = _contrastive_loss(encoder, anchor, other, target, margin=cfg.margin)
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
            f"[siamese] epoch={epoch:03d} train={train_loss:.4f} "
            f"val={val_loss:.4f} patience={patience}"
        )

        if patience >= cfg.early_stopping_patience:
            print("[siamese] early stopping")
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
        seed=seed + 201,
    )
    ref_set = encode_embeddings(
        model=encoder,
        dataset=reference_dataset,
        device=device,
        batch_size=cfg.batch_size_eval,
        num_workers=num_workers,
        normalize=False,
        seed=seed + 203,
    )

    ranked_idx, relevance = rank_embeddings(
        query_embeddings=query_set.embeddings,
        ref_embeddings=ref_set.embeddings,
        query_labels=query_set.labels,
        ref_labels=ref_set.labels,
        metric="l2",
    )
    summary = summarize_retrieval(
        query=query_set,
        reference=ref_set,
        ranked_idx=ranked_idx,
        relevance=relevance,
        topk=topk,
    )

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
        "checkpoint": str(best_path),
        "history_path": str(run_dir / "train_history.jsonl"),
    }
