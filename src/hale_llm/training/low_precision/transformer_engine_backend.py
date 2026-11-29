"""NVIDIA Transformer Engine (Apache-2.0) as the FP8 / FP4 backend, imported only when used."""

from __future__ import annotations

from contextlib import AbstractContextManager
from types import ModuleType
from typing import Any

import torch
from loguru import logger
from torch import nn

from hale_llm.training.low_precision.low_precision_backend import LowPrecisionBackend


class TransformerEngineBackend(LowPrecisionBackend):
    """``te.Linear`` plus TE's autocast context, with the API differences between TE releases
    hidden.

    TE 2.9 renamed ``fp8_autocast(enabled, calibrating, fp8_recipe, fp8_group)`` to
    ``autocast(enabled, calibrating, recipe, amax_reduction_group)`` and deprecated the old name, so
    the context manager is chosen by feature detection rather than by version number.
    """

    def __init__(self, te_module: ModuleType, recipe_module: ModuleType) -> None:
        """``te_module``: ``transformer_engine.pytorch``; ``recipe_module``: ``common.recipe``."""
        self._te = te_module
        self._recipe_module = recipe_module

    @classmethod
    def load(cls) -> TransformerEngineBackend:
        """Import Transformer Engine, or raise ``ValueError`` saying how to get it."""
        try:
            import transformer_engine.pytorch as te
            from transformer_engine.common import recipe
        except ImportError as error:  # also covers a TE build that does not match this torch/CUDA
            raise ValueError(
                "train.lean.precision: fp8 / fp4 needs NVIDIA Transformer Engine, which could not "
                f"be imported ({error}). It is a Linux + CUDA dependency: `uv sync` on a Linux GPU "
                "machine installs it."
            ) from error
        logger.info(
            "FP8 backend: transformer_engine {}", getattr(te, "__version__", "(version unknown)")
        )
        return cls(te, recipe)

    @property
    def linear_class(self) -> type[nn.Module]:
        return self._te.Linear

    @property
    def recipe_module(self) -> ModuleType:
        return self._recipe_module

    def autocast(self, recipe: Any, amax_reduction_group: Any = None) -> AbstractContextManager:
        # TE >= 2.9: te.autocast; older 2.x and 1.x: te.fp8_autocast with the old argument names.
        if hasattr(self._te, "autocast"):
            return self._te.autocast(
                enabled=True, recipe=recipe, amax_reduction_group=amax_reduction_group
            )
        return self._te.fp8_autocast(
            enabled=True, fp8_recipe=recipe, fp8_group=amax_reduction_group
        )

    def compute_capability(self) -> tuple[int, int]:
        return tuple(torch.cuda.get_device_capability())
