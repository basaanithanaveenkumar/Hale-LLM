"""The kernel library behind FP8 training, as the four things the trainer needs from it."""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import AbstractContextManager
from types import ModuleType
from typing import Any

from torch import nn


class LowPrecisionBackend(ABC):
    """What :class:`Fp8Precision` and the converter use of Transformer Engine.

    Hiding TE behind this interface keeps its import lazy (it is Linux/CUDA only) and lets the tests
    on a Mac inject a fake with the same four members.
    """

    @property
    @abstractmethod
    def linear_class(self) -> type[nn.Module]:
        """The low-precision linear, constructed as ``cls(in_features, out_features, bias=,
        params_dtype=, device=)``.

        Its parameters must be called ``weight`` and ``bias`` (as in ``nn.Linear``).
        """

    @property
    @abstractmethod
    def recipe_module(self) -> ModuleType:
        """The recipe classes and ``Format`` (``transformer_engine.common.recipe``)."""

    @abstractmethod
    def autocast(self, recipe: Any, amax_reduction_group: Any = None) -> AbstractContextManager:
        """Context manager in which the converted linears run in low precision."""

    @abstractmethod
    def compute_capability(self) -> tuple[int, int]:
        """``(major, minor)`` of the current CUDA device."""
