"""Name -> low-precision recipe lookup (``train.lean.low_precision.recipe`` in YAML)."""

from __future__ import annotations

from collections.abc import Callable

from hale_llm.registry import NamedRegistry
from hale_llm.training.low_precision.low_precision_recipe import LowPrecisionRecipe

#: Recipe classes keyed by their YAML name: ``delayed``, ``current``, ``mxfp8``, ...
LOW_PRECISION_RECIPES = NamedRegistry("low_precision_recipe")


def register_low_precision_recipe(
    name: str,
) -> Callable[[type[LowPrecisionRecipe]], type[LowPrecisionRecipe]]:
    """Class decorator: select a :class:`LowPrecisionRecipe` as ``low_precision.recipe: <name>``."""

    def decorator(cls: type[LowPrecisionRecipe]) -> type[LowPrecisionRecipe]:
        LOW_PRECISION_RECIPES.add(name, cls)
        cls.name = name
        return cls

    return decorator


def get_low_precision_recipe(name: str) -> LowPrecisionRecipe:
    """A fresh instance of the recipe registered as ``name`` (KeyError lists the names)."""
    return LOW_PRECISION_RECIPES.get(name)()
