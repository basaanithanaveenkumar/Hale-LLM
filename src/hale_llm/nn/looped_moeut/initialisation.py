"""The weight-initialisation helpers of the official MoEUT code (``renorm_keep_std`` and ``renorm_rows``)."""

from __future__ import annotations

import math

import torch


def depth_scale(n_layers: int) -> float:
    """``std_scale = sqrt(2 / n_layers)`` of ``MoEUT.reset_parameters``; ``n_layers`` counts every repetition."""
    return math.sqrt(2.0 / n_layers)


@torch.no_grad()
def renorm_keep_std(weight: torch.Tensor, dim: int = 0) -> None:
    """Make every slice along ``dim`` the same norm, keeping the tensor's overall std (``SigmaMoE.renorm_keep_std``).

    Applied to the sigma-MoE selection matrix ``[E, d]`` with ``dim=1``: all experts start with selection vectors of
    equal length, so none is favoured by its norm alone.
    """
    std = weight.std()
    weight.div_(weight.norm(dim=dim, keepdim=True))
    weight.mul_(std / weight.std())


@torch.no_grad()
def renorm_rows(weight: torch.Tensor) -> None:
    """Unit-normalise every row, then rescale by the row's own std over the new overall std (``SwitchHeadCore``)."""
    row_std = weight.std(dim=-1, keepdim=True)
    weight.div_(weight.norm(dim=-1, keepdim=True))
    weight.mul_(row_std / weight.std())
