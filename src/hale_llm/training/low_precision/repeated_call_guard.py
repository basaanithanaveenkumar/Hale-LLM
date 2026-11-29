"""Raise when a low-precision module runs twice in one autocast region and the recipe forbids it."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator, Mapping

import torch
from torch import nn


class RepeatedCallGuard:
    """Catches the one misuse of DelayedScaling that would otherwise train silently with wrong
    scales.

    Transformer Engine reduces and updates the delayed-scaling amaxes when the autocast region
    exits; a module called a second time inside the region overwrites the amax of its first call
    before that happens ("unsupported behavior", TE ``autocast`` docstring). The looped trunk calls
    its recurrent blocks ~8 times per forward, and a tied, converted output head would be called
    once per MTP depth.

    The guard is a forward pre-hook on every converted module. It only counts calls in regions
    entered with gradients enabled (training): TE skips the amax update when grad is off
    (validation).
    """

    def __init__(self, recipe_name: str) -> None:
        self.recipe_name = recipe_name
        self._names: dict[int, str] = {}
        self._seen: set[int] = set()
        self._active = False

    def attach(self, modules: Mapping[str, nn.Module]) -> None:
        """Watch ``modules`` (name -> module, as in :class:`LinearConversionReport.converted`)."""
        for name, module in modules.items():
            self._names[id(module)] = name
            module.register_forward_pre_hook(self._before_forward)

    @contextlib.contextmanager
    def region(self) -> Iterator[None]:
        """One autocast region: every watched module may run at most once inside it."""
        self._seen.clear()
        self._active = torch.is_grad_enabled()
        try:
            yield
        finally:
            self._active = False
            self._seen.clear()

    def _before_forward(self, module: nn.Module, args) -> None:
        if not self._active:
            return
        key = id(module)
        if key in self._seen:
            raise RuntimeError(
                f"{self._names[key]} ran more than once inside one FP8 autocast region. "
                f"low_precision.recipe={self.recipe_name!r} "
                "(Transformer Engine DelayedScaling with reduce_amax) "
                "does not support that: the second call overwrites the first call's amax. "
                "Use train.lean.low_precision.recipe: current (Float8CurrentScaling), "
                "or exclude the module."
            )
        self._seen.add(key)
