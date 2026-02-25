"""CNN encoder baseline with cosine-similarity retrieval."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from uxo_unfolded.baselines.common import (
    BaselineImageDataset,
    encode_embeddings,
    make_baseline_loader,
    rank_embeddings,
    save_ranked_examples,
    summarize_retrieval,
)
from uxo_unfolded.baselines.models import build_encoder
from uxo_unfolded.utils.io import ensure_dir, load_torch_checkpoint, save_jsonl


@dataclass
class CnnCosineConfig:
    backbone: str = "resnet50"
    pretrained: bool = False
    image_size: int = 224
    embedding_dim: int = 256
    epochs: int = 30
    batch_size: int = 64
    batch_size_eval: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    early_stopping_patience: int = 8


class ClassificationModel(nn.Module):
    def __init__(self, encoder: nn.Module, embedding_dim: int, num_classes: int) -> None:
        """Initialize the instance."""
        super().__init__()
        self.encoder = encoder
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run a forward pass."""
        emb = self.encoder(x)
        return self.classifier(emb)


def run_cnn_cosine_baseline(
    train_dataset: BaselineImageDataset,
    val_dataset: BaselineImageDataset,
    query_dataset: BaselineImageDataset,
    reference_dataset: BaselineImageDataset,
    device: torch.device,
    output_dir: str | Path,
    seed: int,
    topk: list[int],
    cfg: CnnCosineConfig,
    num_workers: int,
) -> dict[str, Any]:
    """Train/evaluate CNN+Cosine baseline and return retrieval metrics."""

    run_dir = ensure_dir(Path(output_dir) / "cnn_cosine")

    num_classes = len(train_dataset.label_to_idx)
    encoder = build_encoder(
        backbone=cfg.backbone,
        embedding_dim=cfg.embedding_dim,
        pretrained=cfg.pretrained,
    )
    model = ClassificationModel(encoder=encoder, embedding_dim=cfg.embedding_dim, num_classes=num_classes).to(device)

    optimizer = AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, cfg.epochs))
    criterion = nn.CrossEntropyLoss()

    train_loader = make_baseline_loader(
        dataset=train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=num_workers,
        seed=seed,
    )
    val_loader = make_baseline_loader(
        dataset=val_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=num_workers,
        seed=seed + 1,
    )

    best_val = float("inf")
    best_path = run_dir / "best.pt"
    patience = 0
    history: list[dict[str, float | int]] = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        train_losses: list[float] = []

        for batch in train_loader:
            x = batch["image"].to(device)
            y = batch["label_idx"].to(device)

            logits = model(x)
            loss = criterion(logits, y)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            train_losses.append(float(loss.item()))

        model.eval()
        val_losses: list[float] = []
        with torch.no_grad():
            for batch in val_loader:
                x = batch["image"].to(device)
                y = batch["label_idx"].to(device)
                logits = model(x)
                loss = criterion(logits, y)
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
                    "encoder_state": model.encoder.state_dict(),
                    "classifier_state": model.classifier.state_dict(),
                    "config": cfg.__dict__,
                    "best_val": best_val,
                },
                best_path,
            )
        else:
            patience += 1

        print(
            f"[cnn+cosine] epoch={epoch:03d} train={train_loss:.4f} "
            f"val={val_loss:.4f} patience={patience}"
        )

        if patience >= cfg.early_stopping_patience:
            print("[cnn+cosine] early stopping")
            break

    save_jsonl(run_dir / "train_history.jsonl", history)

    ckpt = load_torch_checkpoint(best_path, map_location=device)
    model.encoder.load_state_dict(ckpt["encoder_state"])
    model.encoder.eval()

    query_set = encode_embeddings(
        model=model.encoder,
        dataset=query_dataset,
        device=device,
        batch_size=cfg.batch_size_eval,
        num_workers=num_workers,
        normalize=True,
        seed=seed + 301,
    )
    ref_set = encode_embeddings(
        model=model.encoder,
        dataset=reference_dataset,
        device=device,
        batch_size=cfg.batch_size_eval,
        num_workers=num_workers,
        normalize=True,
        seed=seed + 303,
    )

    ranked_idx, relevance = rank_embeddings(
        query_embeddings=query_set.embeddings,
        ref_embeddings=ref_set.embeddings,
        query_labels=query_set.labels,
        ref_labels=ref_set.labels,
        metric="cosine",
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
