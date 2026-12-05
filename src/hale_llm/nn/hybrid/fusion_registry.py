"""Name -> branch-fusion lookup (``model.hybrid.fusion`` in YAML)."""

from __future__ import annotations

from collections.abc import Callable

from torch import nn

from hale_llm.registry import NamedRegistry

FUSIONS = NamedRegistry("fusion")


def register_fusion(name: str) -> Callable[[type], type]:
    """Class decorator: make ``name`` selectable from the config."""

    def decorator(cls: type) -> type:
        FUSIONS.add(name, cls)
        return cls

    return decorator


def build_fusion(name: str, d_model: int) -> nn.Module:
    """Create a fusion module for streams of width ``d_model``."""
    return FUSIONS.get(name)(d_model)
