"""Pick the nn.Linear layers that can run on Transformer Engine's quantized GEMMs."""

from __future__ import annotations

from collections import Counter

from loguru import logger
from torch import nn


class LinearSelector:
    """Choose which ``nn.Linear`` modules to swap.

    A layer stays in high precision when its name contains a ``skip_modules`` substring
    (the output head by default), when a dimension is not a multiple of ``alignment``
    (FP8 GEMMs need multiples of 16, MXFP8 / NVFP4 blocks 32), or when its weight is
    shared with another module (swapping would silently untie a tied embedding / head).
    """

    def __init__(self, skip_modules: list[str], alignment: int) -> None:
        self.skip_modules = list(skip_modules)
        self.alignment = alignment

    def select(self, model: nn.Module) -> list[str]:
        """Return the qualified names of the eligible linears, in module order."""
        # Count every owner of each parameter (remove_duplicate=False lists tied ones twice).
        owners = Counter(id(p) for _, p in model.named_parameters(remove_duplicate=False))
        chosen: list[str] = []
        for name, module in model.named_modules():
            if (
                type(module) is not nn.Linear
            ):  # exact type: never re-wrap an already converted layer
                continue
            reason = self._skip_reason(name, module, owners)
            if reason:
                logger.debug("low-precision: keeping {} in high precision ({})", name, reason)
                continue
            chosen.append(name)
        return chosen

    def _skip_reason(self, name: str, linear: nn.Linear, owners: Counter) -> str | None:
        if any(pattern in name for pattern in self.skip_modules):
            return "listed in skip_modules"
        if linear.in_features % self.alignment or linear.out_features % self.alignment:
            return (
                f"{linear.in_features}x{linear.out_features} is not a multiple of {self.alignment}"
            )
        if any(owners[id(p)] > 1 for p in linear.parameters(recurse=False)):
            return "its weight is shared with another module"
        return None
