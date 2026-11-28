"""Shared flow of every Transformer Engine recipe: check, swap linears, autocast each forward."""

from __future__ import annotations

import contextlib
from abc import abstractmethod
from collections.abc import Iterator
from types import ModuleType
from typing import Any

from loguru import logger
from torch import nn

from hale_llm.quantization.low_precision_converter import LowPrecisionConverter
from hale_llm.quantization.transformer_engine.capability_check import CapabilityCheck
from hale_llm.quantization.transformer_engine.linear_selector import LinearSelector
from hale_llm.quantization.transformer_engine.linear_swapper import LinearSwapper
from hale_llm.quantization.transformer_engine.transformer_engine_api import TransformerEngineApi


class TransformerEngineConverter(LowPrecisionConverter):
    """Template for the ``te_*`` recipes; a subclass only says which recipe and which GPUs.

    Unlike torchao, TE does not bake the format into the module: ``te.pytorch.Linear`` runs
    in high precision unless a forward runs under ``te.pytorch.autocast(recipe=...)``. So
    ``convert`` swaps the layers once and ``forward_context`` turns the recipe on.
    """

    #: Dimensions of a swapped linear must be multiples of this.
    alignment: int = 16

    def __init__(
        self, skip_modules: list[str] | None = None, api: TransformerEngineApi | None = None
    ) -> None:
        self.skip_modules = list(skip_modules or [])
        self.api = api or TransformerEngineApi()
        self._recipe: Any = None  # built lazily: constructing a recipe needs TE

    @abstractmethod
    def capability(self) -> CapabilityCheck:
        """The TE probe and the hardware this recipe needs."""

    @abstractmethod
    def build_recipe(self, recipes: ModuleType) -> Any:
        """Build the recipe object from ``transformer_engine.common.recipe``."""

    def check_supported(self, device: str) -> None:
        """Fail on CPU / MPS, without TE, or on a GPU too old for the recipe."""
        self.capability().check(device, self.api)

    def convert(self, model: nn.Module) -> nn.Module:
        """Swap eligible ``nn.Linear`` layers for ``te.pytorch.Linear`` in place."""
        # Step 1: choose the layers (skip list, alignment, tied weights).
        names = LinearSelector(self.skip_modules, self.alignment).select(model)
        # Step 2: swap them, copying weights and hiding TE's _extra_state from checkpoints.
        LinearSwapper(self.api.pytorch()).swap(model, names)
        n_linear = sum(type(m) is nn.Linear for m in model.modules())
        logger.info(
            "{}: {} linear layers on Transformer Engine, {} kept in high precision",
            self.name,
            len(names),
            n_linear,
        )
        if not names:
            logger.warning("{}: no linear layer was eligible, the recipe has no effect", self.name)
        return model

    @contextlib.contextmanager
    def forward_context(self) -> Iterator[None]:
        """Run the forward with TE's quantized GEMMs under this converter's recipe."""
        if self._recipe is None:
            self._recipe = self.build_recipe(self.api.recipes())
        with self.api.autocast(self._recipe):
            yield
