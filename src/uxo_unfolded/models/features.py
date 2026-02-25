"""Feature extraction for the parametric vector h(p, L/D)."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import savgol_coeffs, savgol_filter

from uxo_unfolded.config import ModelConfig, PreprocessConfig


@lru_cache(maxsize=16)
def _cached_savgol_kernel(window: int, polyorder: int) -> np.ndarray:
    """Return cached Savitzky-Golay filter coefficients."""
    return savgol_coeffs(window_length=window, polyorder=polyorder, deriv=0).astype(np.float32)


def _savgol_torch(profile: torch.Tensor, window: int, polyorder: int) -> torch.Tensor:
    """Apply Savitzky-Golay smoothing to a batched 1D profile tensor."""
    kernel_np = _cached_savgol_kernel(window, polyorder)
    kernel = torch.from_numpy(kernel_np).to(profile.device, dtype=profile.dtype)
    kernel = kernel.view(1, 1, -1)

    pad = window // 2
    x = profile.unsqueeze(1)
    x = F.pad(x, (pad, pad), mode="replicate")
    return F.conv1d(x, kernel).squeeze(1)


def _first_derivative_torch(x: torch.Tensor) -> torch.Tensor:
    """Compute central finite differences along the last dimension."""
    d = torch.zeros_like(x)
    d[:, 1:-1] = 0.5 * (x[:, 2:] - x[:, :-2])
    d[:, 0] = x[:, 1] - x[:, 0]
    d[:, -1] = x[:, -1] - x[:, -2]
    return d


def extract_theta_prof_torch(
    profile: torch.Tensor,
    validity: torch.Tensor,
    eigen_ratio: torch.Tensor,
    preprocess_cfg: PreprocessConfig,
    model_cfg: ModelConfig,
) -> torch.Tensor:
    """Differentiable feature block used in consistency loss.

    Returns [tau, profile(64), fourier(8)] with dimension 1 + N + K.
    """

    n_bins = model_cfg.profile_bins
    if profile.shape[1] != n_bins:
        raise ValueError(f"Expected profile bins={n_bins}, got {profile.shape[1]}")

    smooth = _savgol_torch(profile, preprocess_cfg.savgol_window, preprocess_cfg.savgol_polyorder)
    deriv = torch.abs(_first_derivative_torch(smooth))

    centers = (torch.arange(n_bins, device=profile.device, dtype=profile.dtype) + 0.5) / n_bins
    front_idx = centers <= 0.1
    back_idx = centers >= 0.9

    front_slope = deriv[:, front_idx].mean(dim=1)
    back_slope = deriv[:, back_idx].mean(dim=1)
    tau = (front_slope + preprocess_cfg.eps) / (back_slope + preprocess_cfg.eps)

    front_cov = validity[:, front_idx].mean(dim=1)
    back_cov = validity[:, back_idx].mean(dim=1)

    low_coverage = torch.minimum(front_cov, back_cov) < preprocess_cfg.consensus_beta
    near_isotropic = eigen_ratio < preprocess_cfg.isotropy_threshold
    tau = torch.where(low_coverage | near_isotropic, torch.zeros_like(tau), tau)

    fft_coeff = torch.fft.rfft(smooth, dim=1)
    dc = torch.abs(fft_coeff[:, 0]).clamp_min(preprocess_cfg.eps)
    k = model_cfg.fourier_k
    fourier = torch.abs(fft_coeff[:, 1 : k + 1]) / dc.unsqueeze(1)

    return torch.cat([tau.unsqueeze(1), profile, fourier], dim=1)


def _inflection_count(profile_smooth: np.ndarray, gamma: float) -> float:
    """Count sign changes in the second derivative above the noise floor gamma."""
    second = np.gradient(np.gradient(profile_smooth))
    sign = np.sign(second)
    strong = np.abs(second) > gamma

    change = (sign[1:] * sign[:-1] < 0) & strong[1:] & strong[:-1]
    return float(np.sum(change))


def extract_theta_numpy(
    profile: np.ndarray,
    validity: np.ndarray,
    length_diameter: float,
    eigen_ratio: float,
    mean_length_diameter: float,
    preprocess_cfg: PreprocessConfig,
    model_cfg: ModelConfig,
) -> np.ndarray:
    """Deterministic paper feature vector h(p, L/D)."""

    p = np.asarray(profile, dtype=np.float32)
    v = np.asarray(validity, dtype=np.float32)

    n_bins = model_cfg.profile_bins
    if p.shape[0] != n_bins:
        raise ValueError(f"Expected profile bins={n_bins}, got {p.shape[0]}")

    smooth = savgol_filter(
        p,
        window_length=preprocess_cfg.savgol_window,
        polyorder=preprocess_cfg.savgol_polyorder,
        mode="nearest",
    ).astype(np.float32)

    deriv = np.abs(np.gradient(smooth))
    centers = (np.arange(n_bins, dtype=np.float32) + 0.5) / n_bins
    front_idx = centers <= 0.1
    back_idx = centers >= 0.9

    front_slope = float(np.mean(deriv[front_idx])) if np.any(front_idx) else 0.0
    back_slope = float(np.mean(deriv[back_idx])) if np.any(back_idx) else 0.0
    tau = (front_slope + preprocess_cfg.eps) / (back_slope + preprocess_cfg.eps)

    front_cov = float(np.mean(v[front_idx])) if np.any(front_idx) else 0.0
    back_cov = float(np.mean(v[back_idx])) if np.any(back_idx) else 0.0

    if np.isnan(length_diameter) or np.isinf(length_diameter) or length_diameter <= 0:
        ld = mean_length_diameter
    else:
        ld = float(length_diameter)

    if min(front_cov, back_cov) < preprocess_cfg.consensus_beta:
        ld = mean_length_diameter
        tau = 0.0

    if eigen_ratio < preprocess_cfg.isotropy_threshold:
        tau = 0.0

    n_inflection = _inflection_count(smooth, gamma=preprocess_cfg.inflection_gamma)

    fft_coeff = np.fft.rfft(smooth)
    dc = max(np.abs(fft_coeff[0]), preprocess_cfg.eps)
    k = model_cfg.fourier_k
    fourier = np.abs(fft_coeff[1 : k + 1]) / dc

    theta = np.concatenate(
        [
            np.array([ld, tau], dtype=np.float32),
            p.astype(np.float32),
            np.array([n_inflection], dtype=np.float32),
            fourier.astype(np.float32),
        ]
    )

    expected = model_cfg.embedding_dim
    if theta.shape[0] != expected:
        raise ValueError(f"Unexpected theta dim {theta.shape[0]}, expected {expected}")

    return theta.astype(np.float32)
