"""Interface of a way to re-run a window of a trained model's blocks at inference (``model.retrofit_mode``)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import torch
from torch import nn


class WindowRunner(ABC):
    """Runs the blocks ``layers[start:end]`` of a trained model in some looped order, without training anything.

    The blocks before ``start`` and from ``end`` on are run once, in order, by the backbone; a runner only decides what
    happens inside the window. Every runner keeps the shape ``[B, S, D]``.

    Args:
        start: first block of the window (0-based, inclusive).
        end: one past the last block of the window (exclusive).
        repeats: ``K``, how many times the window is iterated (its meaning depends on the mode).
        n_layers: total number of blocks of the trained model, for the bounds check.
    """

    #: Name used in ``model.retrofit_mode`` (set by the registry decorator).
    name: str = "base"

    def __init__(self, start: int, end: int, repeats: int, n_layers: int) -> None:
        if not 0 <= start < end <= n_layers:
            raise ValueError(
                f"retrofit window [{start}, {end}) must satisfy 0 <= start < end <= n_layers={n_layers}"
            )
        if repeats < 1:
            raise ValueError(f"retrofit_repeats={repeats} must be at least 1")
        self.start, self.end, self.repeats, self.n_layers = start, end, repeats, n_layers

    @abstractmethod
    def run(self, layers: Sequence[nn.Module], hidden: torch.Tensor, mask_args: tuple) -> torch.Tensor:
        """``hidden`` ``[B, S, D]`` entering block ``start`` -> the state ``[B, S, D]`` that enters block ``end``.

        ``layers`` is the model's full list of blocks; ``mask_args`` is ``(positions, key_padding, document_mask)``.
        """

    def describe(self) -> str:
        """One line for the log."""
        return f"{self.name} window=[{self.start}, {self.end}) K={self.repeats}"
