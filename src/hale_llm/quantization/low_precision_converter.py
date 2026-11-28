"""The interface every FP8 / FP4 training backend implements."""

from __future__ import annotations

import contextlib
from abc import ABC, abstractmethod
from collections.abc import Iterator

from torch import nn


class LowPrecisionConverter(ABC):
    """Turns a model into one whose matmuls run in FP8 or FP4, the way TorchTitan does.

    The lean trainer calls the three methods in this order:

        1. ``check_supported(device)`` -- fail early, with a clear message, on the wrong
           hardware or when the kernel library is missing.
        2. ``convert(model)`` -- swap ``nn.Linear`` layers for low-precision ones, in place.
           Called after ``model.to(device)`` and before ``torch.compile``.
        3. ``forward_context()`` -- wraps every forward pass (some backends, such as
           Transformer Engine, need a context manager around the forward).

    Invariant: master weights stay in high precision and ``model.state_dict()`` keeps the
    same keys as the unconverted model, so checkpoints load into a plain model for chat.
    """

    #: Registry name, set by :func:`register_low_precision`.
    name: str = ""

    @abstractmethod
    def check_supported(self, device: str) -> None:
        """Raise :class:`LowPrecisionUnavailableError` if this recipe cannot run on ``device``."""

    @abstractmethod
    def convert(self, model: nn.Module) -> nn.Module:
        """Swap eligible linear layers in place and return the model."""

    @contextlib.contextmanager
    def forward_context(self) -> Iterator[None]:
        """Context for each forward pass; does nothing unless a backend needs it."""
        yield
