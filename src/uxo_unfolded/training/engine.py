"""Training engine for the unfolded shape network."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from uxo_unfolded.config import ExperimentConfig
from uxo_unfolded.data import augment_mask, preprocess_mask
from uxo_unfolded.models import UnfoldedShapeNetwork, extract_theta_prof_torch
from uxo_unfolded.training.losses import weighted_huber_loss
from uxo_unfolded.utils.io import ensure_dir, save_jsonl


ITERATION_PROGRESS_PRINT_INTERVAL = 100


@dataclass
class DatasetStatistics:
    mean_profile: np.ndarray
    mean_length_diameter: float


@dataclass
class TrainingOutputs:
    run_dir: Path
    best_checkpoint: Path
    last_checkpoint: Path
    history_path: Path
    statistics: DatasetStatistics


def compute_dataset_statistics(dataset, cfg: ExperimentConfig) -> DatasetStatistics:
    """Compute p^(0) and mean L/D from the training split."""

    profiles: list[np.ndarray] = []
    ld_values: list[float] = []

    for sample in tqdm(dataset, desc="stats", leave=False):
        prep = preprocess_mask(sample["mask"], cfg.preprocess)
        if prep.valid_bins == 0:
            continue
        profiles.append(prep.profile)
        if np.isfinite(prep.length_diameter) and prep.length_diameter > 0:
            ld_values.append(float(prep.length_diameter))

    if not profiles:
        mean_profile = np.full(cfg.model.profile_bins, 0.5, dtype=np.float32)
    else:
        mean_profile = np.mean(np.stack(profiles, axis=0), axis=0).astype(np.float32)

    mean_ld = float(np.mean(ld_values)) if ld_values else 2.5
    return DatasetStatistics(mean_profile=mean_profile, mean_length_diameter=mean_ld)


def build_model(cfg: ExperimentConfig, stats: DatasetStatistics, device: torch.device) -> UnfoldedShapeNetwork:
    """Instantiate an UnfoldedShapeNetwork from config and move it to device."""
    model = UnfoldedShapeNetwork(
        profile_bins=cfg.model.profile_bins,
        unfold_steps=cfg.model.unfold_steps,
        hidden_dims=cfg.model.hidden_dims,
        spectral_bound=cfg.model.spectral_bound,
        prior_profile=torch.from_numpy(stats.mean_profile),
    )
    return model.to(device)


def _batch_to_tensors(
    batch: list[dict[str, object]],
    cfg: ExperimentConfig,
    device: torch.device,
    include_augmentation: bool,
    epoch: int,
    step: int,
) -> dict[str, torch.Tensor] | None:
    """Preprocess a batch of mask samples into profile/validity tensors with optional augmentation."""
    profiles: list[np.ndarray] = []
    validity: list[np.ndarray] = []
    eigen_ratios: list[float] = []

    aug_profiles: list[np.ndarray] = []
    aug_validity: list[np.ndarray] = []
    aug_eigen_ratios: list[float] = []

    rng = np.random.default_rng(cfg.seed + epoch * 100_003 + step * 37)

    for i, sample in enumerate(batch):
        mask = np.asarray(sample["mask"], dtype=np.bool_)
        prep = preprocess_mask(mask, cfg.preprocess)
        if prep.valid_bins == 0:
            continue

        profiles.append(prep.profile)
        validity.append(prep.validity)
        eigen_ratios.append(prep.eigen_ratio)

        if include_augmentation:
            aug_seed = int(rng.integers(0, 2**31 - 1)) + i
            mask_aug = augment_mask(mask, cfg.augmentation, seed=aug_seed)
            aug_prep = preprocess_mask(mask_aug, cfg.preprocess)
            if aug_prep.valid_bins == 0:
                aug_prep = prep

            aug_profiles.append(aug_prep.profile)
            aug_validity.append(aug_prep.validity)
            aug_eigen_ratios.append(aug_prep.eigen_ratio)

    if not profiles:
        return None

    payload: dict[str, torch.Tensor] = {
        "profile": torch.from_numpy(np.stack(profiles, axis=0)).float().to(device),
        "validity": torch.from_numpy(np.stack(validity, axis=0)).float().to(device),
        "eigen_ratio": torch.tensor(eigen_ratios, dtype=torch.float32, device=device),
    }

    if include_augmentation:
        payload["aug_profile"] = torch.from_numpy(np.stack(aug_profiles, axis=0)).float().to(device)
        payload["aug_validity"] = torch.from_numpy(np.stack(aug_validity, axis=0)).float().to(device)
        payload["aug_eigen_ratio"] = torch.tensor(aug_eigen_ratios, dtype=torch.float32, device=device)

    return payload


def _checkpoint_payload(
    cfg: ExperimentConfig,
    model: UnfoldedShapeNetwork,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    stats: DatasetStatistics,
    epoch: int,
    best_val: float,
) -> dict[str, object]:
    """Assemble the dictionary saved in each checkpoint file."""
    return {
        "epoch": epoch,
        "best_val": best_val,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "config": cfg.to_dict(),
        "mean_profile": stats.mean_profile,
        "mean_length_diameter": stats.mean_length_diameter,
    }


def _maybe_print_iteration_progress(
    phase: str,
    epoch: int,
    step: int,
    total_steps: int | None,
    interval: int,
) -> None:
    """Print iteration progress at fixed intervals and on final step."""

    should_print = step % interval == 0
    if total_steps is not None and step == total_steps:
        should_print = True

    if not should_print:
        return

    if total_steps is None:
        print(f"Epoch {epoch:03d} | {phase} step {step}")
    else:
        print(f"Epoch {epoch:03d} | {phase} step {step}/{total_steps}")


def train_model(
    cfg: ExperimentConfig,
    model: UnfoldedShapeNetwork,
    train_loader,
    val_loader,
    stats: DatasetStatistics,
    device: torch.device,
) -> TrainingOutputs:
    """Run full training with checkpointing and early stopping."""

    run_dir = ensure_dir(Path(cfg.output_dir) / cfg.run_name)
    ckpt_dir = ensure_dir(run_dir / "checkpoints")

    optimizer = AdamW(
        model.parameters(),
        lr=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.training.epochs)

    best_val = float("inf")
    patience = 0
    history: list[dict[str, float | int]] = []
    history_path = run_dir / "train_history.jsonl"

    best_ckpt_path = ckpt_dir / "best.pt"
    last_ckpt_path = ckpt_dir / "last.pt"

    for epoch in range(1, cfg.training.epochs + 1):
        model.train()

        train_losses: list[float] = []
        train_recon: list[float] = []
        train_cons: list[float] = []
        train_total_steps = len(train_loader) if hasattr(train_loader, "__len__") else None

        progress = tqdm(train_loader, desc=f"epoch {epoch:03d} train", leave=False)
        for step, batch in enumerate(progress, start=1):
            _maybe_print_iteration_progress(
                phase="train",
                epoch=epoch,
                step=step,
                total_steps=train_total_steps,
                interval=ITERATION_PROGRESS_PRINT_INTERVAL,
            )
            payload = _batch_to_tensors(
                batch=batch,
                cfg=cfg,
                device=device,
                include_augmentation=True,
                epoch=epoch,
                step=step,
            )
            if payload is None:
                continue

            profile = payload["profile"]
            validity = payload["validity"]
            eigen_ratio = payload["eigen_ratio"]

            aug_profile = payload["aug_profile"]
            aug_validity = payload["aug_validity"]
            aug_eigen_ratio = payload["aug_eigen_ratio"]

            pred = model(profile, validity)
            pred_aug = model(aug_profile, aug_validity)

            loss_recon = weighted_huber_loss(
                pred=pred,
                target=profile,
                validity=validity,
                delta=cfg.training.huber_delta,
            )

            theta_prof = extract_theta_prof_torch(
                profile=pred,
                validity=validity,
                eigen_ratio=eigen_ratio,
                preprocess_cfg=cfg.preprocess,
                model_cfg=cfg.model,
            )
            theta_prof_aug = extract_theta_prof_torch(
                profile=pred_aug,
                validity=aug_validity,
                eigen_ratio=aug_eigen_ratio,
                preprocess_cfg=cfg.preprocess,
                model_cfg=cfg.model,
            )

            loss_cons = torch.mean((theta_prof - theta_prof_aug) ** 2)
            loss = loss_recon + cfg.training.lambda_consistency * loss_cons

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.training.grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip_norm)
            optimizer.step()

            train_losses.append(float(loss.item()))
            train_recon.append(float(loss_recon.item()))
            train_cons.append(float(loss_cons.item()))

            progress.set_postfix(
                loss=f"{np.mean(train_losses):.4f}",
                recon=f"{np.mean(train_recon):.4f}",
                cons=f"{np.mean(train_cons):.4f}",
            )

        model.eval()
        val_losses: list[float] = []
        val_total_steps = len(val_loader) if hasattr(val_loader, "__len__") else None
        with torch.no_grad():
            for step, batch in enumerate(val_loader, start=1):
                _maybe_print_iteration_progress(
                    phase="val",
                    epoch=epoch,
                    step=step,
                    total_steps=val_total_steps,
                    interval=ITERATION_PROGRESS_PRINT_INTERVAL,
                )
                payload = _batch_to_tensors(
                    batch=batch,
                    cfg=cfg,
                    device=device,
                    include_augmentation=False,
                    epoch=epoch,
                    step=step,
                )
                if payload is None:
                    continue

                profile = payload["profile"]
                validity = payload["validity"]

                pred = model(profile, validity)
                loss = weighted_huber_loss(
                    pred=pred,
                    target=profile,
                    validity=validity,
                    delta=cfg.training.huber_delta,
                )
                val_losses.append(float(loss.item()))

        train_loss = float(np.mean(train_losses)) if train_losses else float("inf")
        recon_loss = float(np.mean(train_recon)) if train_recon else float("inf")
        cons_loss = float(np.mean(train_cons)) if train_cons else float("inf")
        val_loss = float(np.mean(val_losses)) if val_losses else float("inf")

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_recon": recon_loss,
            "train_cons": cons_loss,
            "val_loss": val_loss,
            "lr": float(optimizer.param_groups[0]["lr"]),
        }
        history.append(row)
        save_jsonl(history_path, history)

        scheduler.step()

        torch.save(
            _checkpoint_payload(cfg, model, optimizer, scheduler, stats, epoch=epoch, best_val=best_val),
            last_ckpt_path,
        )

        if val_loss < best_val:
            best_val = val_loss
            patience = 0
            torch.save(
                _checkpoint_payload(
                    cfg,
                    model,
                    optimizer,
                    scheduler,
                    stats,
                    epoch=epoch,
                    best_val=best_val,
                ),
                best_ckpt_path,
            )
        else:
            patience += 1

        print(
            f"Epoch {epoch:03d} | train={train_loss:.4f} (recon={recon_loss:.4f}, "
            f"cons={cons_loss:.4f}) | val={val_loss:.4f} | patience={patience}"
        )

        if patience >= cfg.training.early_stopping_patience:
            print(f"Early stopping triggered at epoch {epoch}.")
            break

    return TrainingOutputs(
        run_dir=run_dir,
        best_checkpoint=best_ckpt_path,
        last_checkpoint=last_ckpt_path,
        history_path=history_path,
        statistics=stats,
    )
