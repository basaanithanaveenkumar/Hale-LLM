"""Registry of FP8 / FP4 converters (``train.lean.low_precision.recipe`` in YAML)."""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

from loguru import logger

from hale_llm.registry.named_registry import NamedRegistry

T = TypeVar("T")

#: Converter classes keyed by recipe name, e.g. ``none``, ``torchao_mxfp8``, ``te_fp8``.
LOW_PRECISION_REGISTRY = NamedRegistry("low_precision")


def register_low_precision(name: str) -> Callable[[type[T]], type[T]]:
    """Class decorator: make a converter selectable as ``low_precision.recipe: <name>``."""

    def decorator(cls: type[T]) -> type[T]:
        LOW_PRECISION_REGISTRY.add(name, cls)
        cls.name = name  # type: ignore[attr-defined]
        return cls

    return decorator


def build_low_precision(settings, device: str):
    """Build the converter named in ``settings`` and check it can run on ``device``.

    ``settings`` is a :class:`~hale_llm.config.sections.low_precision.LowPrecisionConfig`.
    """
    # Step 1: look the recipe up (KeyError lists the registered names).
    cls = LOW_PRECISION_REGISTRY.get(settings.recipe)
    # Step 2: build it with the shared skip list plus the recipe's own options.
    converter = cls(skip_modules=list(settings.skip_modules), **settings.options)
    # Step 3: fail before training starts, not on the first matmul.
    converter.check_supported(device)
    logger.info("low-precision recipe={} skip_modules={}", settings.recipe, settings.skip_modules)
    return converter
