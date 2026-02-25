"""Loss functions for unfolded training."""

from __future__ import annotations

import torch


def weighted_huber_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    validity: torch.Tensor,
    delta: float,
) -> torch.Tensor:
    """Validity-weighted Huber reconstruction objective from the paper."""

    error = pred - target
    abs_error = torch.abs(error)

    quadratic = torch.minimum(abs_error, torch.tensor(delta, device=pred.device, dtype=pred.dtype))
    linear = abs_error - quadratic
    huber = 0.5 * quadratic**2 + delta * linear

    weighted = huber * validity
    valid_count = validity.sum(dim=1).clamp_min(1.0)
    per_sample = weighted.sum(dim=1) / valid_count

    has_valid = validity.sum(dim=1) > 0
    if not torch.any(has_valid):
        return pred.new_tensor(0.0)

    return per_sample[has_valid].mean()
