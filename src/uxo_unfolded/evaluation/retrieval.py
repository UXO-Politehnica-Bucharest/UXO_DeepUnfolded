"""Embedding extraction and nearest-neighbour retrieval."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from uxo_unfolded.config import ExperimentConfig
from uxo_unfolded.data import preprocess_mask
from uxo_unfolded.models import UnfoldedShapeNetwork, extract_theta_numpy
from uxo_unfolded.utils.io import load_torch_checkpoint


@dataclass
class EncodedSet:
    theta: np.ndarray
    labels: list[str]
    sample_ids: list[str]


@dataclass
class ThetaStats:
    mean: np.ndarray
    std: np.ndarray


def encode_dataset(
    model: UnfoldedShapeNetwork,
    dataset,
    cfg: ExperimentConfig,
    mean_length_diameter: float,
    device: torch.device,
) -> EncodedSet:
    """Encode a dataset into theta vectors using trained unfolding."""

    model.eval()

    theta_list: list[np.ndarray] = []
    labels: list[str] = []
    sample_ids: list[str] = []

    with torch.no_grad():
        for sample in dataset:
            mask = np.asarray(sample["mask"], dtype=np.bool_)
            prep = preprocess_mask(mask, cfg.preprocess)

            if prep.valid_bins == 0:
                r_obs = model.prior_profile.detach().cpu().numpy().astype(np.float32)
                validity = np.zeros_like(r_obs, dtype=np.float32)
                ld = mean_length_diameter
                eig_ratio = cfg.preprocess.isotropy_threshold
            else:
                r_obs = prep.profile
                validity = prep.validity
                ld = prep.length_diameter
                eig_ratio = prep.eigen_ratio

            profile_t = torch.from_numpy(r_obs).float().unsqueeze(0).to(device)
            validity_t = torch.from_numpy(validity).float().unsqueeze(0).to(device)

            pred = model(profile_t, validity_t).squeeze(0).cpu().numpy().astype(np.float32)
            theta = extract_theta_numpy(
                profile=pred,
                validity=validity,
                length_diameter=ld,
                eigen_ratio=eig_ratio,
                mean_length_diameter=mean_length_diameter,
                preprocess_cfg=cfg.preprocess,
                model_cfg=cfg.model,
            )

            theta_list.append(theta)
            labels.append(str(sample["label"]))
            sample_ids.append(str(sample.get("sample_id", sample.get("image_id", "unknown"))))

    if not theta_list:
        return EncodedSet(theta=np.zeros((0, cfg.model.embedding_dim), dtype=np.float32), labels=[], sample_ids=[])

    return EncodedSet(theta=np.stack(theta_list, axis=0), labels=labels, sample_ids=sample_ids)


def compute_theta_stats(theta: np.ndarray, eps: float = 1e-8) -> ThetaStats:
    """Compute per-dimension mean and standard deviation over theta vectors."""
    if theta.ndim != 2:
        raise ValueError(f"Expected rank-2 theta, got {theta.shape}")

    mean = theta.mean(axis=0)
    std = theta.std(axis=0)
    std = np.where(std < eps, 1.0, std)
    return ThetaStats(mean=mean.astype(np.float32), std=std.astype(np.float32))


def standardize(theta: np.ndarray, stats: ThetaStats) -> np.ndarray:
    """Z-score standardise theta vectors using precomputed statistics."""
    return ((theta - stats.mean[None, :]) / stats.std[None, :]).astype(np.float32)


def rank_queries(
    query_theta: np.ndarray,
    ref_theta: np.ndarray,
    query_labels: list[str],
    ref_labels: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted reference indices and relevance matrix [Q, R]."""

    if query_theta.shape[1] != ref_theta.shape[1]:
        raise ValueError(
            f"Embedding dimension mismatch: {query_theta.shape[1]} vs {ref_theta.shape[1]}"
        )

    dists = np.linalg.norm(query_theta[:, None, :] - ref_theta[None, :, :], axis=2)
    ranked_idx = np.argsort(dists, axis=1)

    ref_labels_arr = np.array(ref_labels)
    relevance = np.zeros_like(ranked_idx, dtype=bool)
    for i, label in enumerate(query_labels):
        relevance[i] = ref_labels_arr[ranked_idx[i]] == label

    return ranked_idx, relevance


def load_checkpoint_model(
    checkpoint_path: str | Path,
    device: torch.device,
) -> tuple[dict, UnfoldedShapeNetwork]:
    """Load checkpoint and instantiate model for inference."""

    ckpt = load_torch_checkpoint(checkpoint_path, map_location=device)
    cfg_dict = ckpt["config"]

    profile_bins = cfg_dict["model"]["profile_bins"]
    unfold_steps = cfg_dict["model"]["unfold_steps"]
    hidden_dims = cfg_dict["model"]["hidden_dims"]
    spectral_bound = cfg_dict["model"]["spectral_bound"]

    prior = torch.tensor(ckpt["mean_profile"], dtype=torch.float32)
    model = UnfoldedShapeNetwork(
        profile_bins=profile_bins,
        unfold_steps=unfold_steps,
        hidden_dims=hidden_dims,
        spectral_bound=spectral_bound,
        prior_profile=prior,
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    return ckpt, model
