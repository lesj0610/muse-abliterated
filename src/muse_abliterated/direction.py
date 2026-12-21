# SPDX-License-Identifier: Apache-2.0
"""Validation of the refusal direction and lambda, shared by the CLI and the
runtime so a checkpoint the CLI writes is one the plugin accepts. Imports
nothing from vLLM."""

import math
from collections.abc import Sequence

import torch

# lambda 1 removes the component along the direction, 2 reflects it; beyond
# that the component comes back with the opposite sign and growing.
MAX_LAMBDA = 2.0


def unit_direction(values: Sequence[float] | torch.Tensor, hidden_size: int) -> torch.Tensor:
    """``values`` as a flat fp32 unit vector of ``hidden_size`` entries."""
    direction = torch.as_tensor(values, dtype=torch.float32)
    if direction.dim() > 1 and sum(n > 1 for n in direction.shape) <= 1:
        direction = direction.flatten()  # (1, H) or (H, 1) from a saved matrix row
    if direction.dim() != 1 or direction.numel() != hidden_size:
        raise ValueError(
            f"abliteration direction has shape {tuple(direction.shape)}, the model "
            f"needs one vector of hidden_size {hidden_size}"
        )
    norm = direction.norm()
    if not (torch.isfinite(norm) and norm > 0):
        raise ValueError(f"abliteration direction norm is {norm.item()}")
    return direction / norm


def fold_lambda(unit: torch.Tensor, lam: object) -> torch.Tensor:
    """The buffer the hooks read: ``sqrt(lam) * unit`` in fp32.

    The result must be finite and non-zero: a lambda that underflows to a zero
    buffer would run the model unabliterated without saying so.
    """
    try:
        if isinstance(lam, bool):  # a JSON ``true`` would pass as 1.0
            raise TypeError
        value = float(lam)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        raise ValueError(f"abliteration lambda must be a number, got {lam!r}") from None
    if not (math.isfinite(value) and 0.0 < value <= MAX_LAMBDA):
        raise ValueError(
            f"abliteration lambda must be positive and at most {MAX_LAMBDA}, got {value}"
        )
    folded = unit * math.sqrt(value)
    if not (torch.isfinite(folded).all() and folded.norm() > 0):
        raise ValueError(
            f"abliteration lambda {value} is too small: the direction folds to "
            "zero in float32"
        )
    return folded
