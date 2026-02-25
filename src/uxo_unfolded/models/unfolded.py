"""Deep unfolded architecture for profile refinement."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import spectral_norm


class ScaledSpectralLinear(nn.Module):
    """Spectral-normalized linear layer with explicit Lipschitz scaling."""

    def __init__(self, in_features: int, out_features: int, spectral_bound: float) -> None:
        """Initialize the instance."""
        super().__init__()
        self.linear = spectral_norm(nn.Linear(in_features, out_features))
        self.scale = float(spectral_bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run a forward pass."""
        return self.linear(x) * self.scale


class UnfoldStepMLP(nn.Module):
    """One unfolded step g_{phi_t}: R^{3N} -> R^N."""

    def __init__(
        self,
        profile_bins: int,
        hidden_dims: list[int],
        spectral_bound: float,
    ) -> None:
        """Initialize the instance."""
        super().__init__()

        dims = [3 * profile_bins, *hidden_dims, profile_bins]
        layers: list[nn.Module] = []
        for i in range(len(dims) - 1):
            layers.append(ScaledSpectralLinear(dims[i], dims[i + 1], spectral_bound))
            if i < len(dims) - 2:
                layers.append(nn.ReLU(inplace=False))

        self.net = nn.Sequential(*layers)

    def forward(self, p: torch.Tensor, r_obs: torch.Tensor, validity: torch.Tensor) -> torch.Tensor:
        """Run a forward pass."""
        residual = validity * (r_obs - p)
        x = torch.cat([p, r_obs, residual], dim=1)
        p_next = self.net(x)
        return torch.clamp(p_next, min=0.0, max=1.0)


class UnfoldedShapeNetwork(nn.Module):
    """Unshared deep unfolding model with T learned iterative blocks."""

    def __init__(
        self,
        profile_bins: int,
        unfold_steps: int,
        hidden_dims: list[int],
        spectral_bound: float,
        prior_profile: torch.Tensor | None = None,
    ) -> None:
        """Initialize the instance."""
        super().__init__()

        self.profile_bins = profile_bins
        self.unfold_steps = unfold_steps

        self.steps = nn.ModuleList(
            [
                UnfoldStepMLP(
                    profile_bins=profile_bins,
                    hidden_dims=hidden_dims,
                    spectral_bound=spectral_bound,
                )
                for _ in range(unfold_steps)
            ]
        )

        if prior_profile is None:
            prior_profile = torch.full((profile_bins,), 0.5, dtype=torch.float32)
        self.register_buffer("prior_profile", prior_profile.float())

    def set_prior_profile(self, prior_profile: torch.Tensor) -> None:
        """Replace the prior profile buffer used as p^(0) initialisation."""
        if prior_profile.ndim != 1 or prior_profile.shape[0] != self.profile_bins:
            raise ValueError(
                f"Expected prior shape ({self.profile_bins},), got {tuple(prior_profile.shape)}"
            )
        self.prior_profile.copy_(prior_profile.to(self.prior_profile.device, dtype=torch.float32))

    def forward(
        self,
        r_obs: torch.Tensor,
        validity: torch.Tensor,
        p0: torch.Tensor | None = None,
        return_all: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """Run T unfolded updates.

        Args:
            r_obs: [B, N] observed profile
            validity: [B, N] binary/soft validity mask
            p0: optional [N] or [B, N] initial profile
        """

        if r_obs.ndim != 2 or validity.ndim != 2:
            raise ValueError("r_obs and validity must be rank-2 tensors [B, N]")
        if r_obs.shape != validity.shape:
            raise ValueError(f"Shape mismatch: r_obs {r_obs.shape} vs validity {validity.shape}")

        batch_size, n_bins = r_obs.shape
        if n_bins != self.profile_bins:
            raise ValueError(f"Expected N={self.profile_bins}, got {n_bins}")

        if p0 is None:
            p = self.prior_profile.unsqueeze(0).expand(batch_size, -1)
        elif p0.ndim == 1:
            p = p0.unsqueeze(0).expand(batch_size, -1)
        elif p0.ndim == 2:
            p = p0
        else:
            raise ValueError(f"Unsupported p0 shape: {p0.shape}")

        p = p.to(r_obs.device, dtype=r_obs.dtype)
        states: list[torch.Tensor] = [p]

        for step in self.steps:
            p = step(p, r_obs, validity)
            if return_all:
                states.append(p)

        if return_all:
            return p, states
        return p
