"""The interface every branch fusion implements."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch import nn


class BranchFusion(nn.Module, ABC):
    """Merges the updates of the two branches of a parallel layer into one update of the residual stream."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = d_model

    def reset_parameters(self) -> None:
        """Set the starting weights. Called after the model-wide init, which would otherwise overwrite them."""

    @abstractmethod
    def forward(self, hidden: torch.Tensor, moe_update: torch.Tensor, loop_update: torch.Tensor) -> torch.Tensor:
        """All inputs and the result are ``[B, S, D]``. ``hidden`` is the input both branches received."""
