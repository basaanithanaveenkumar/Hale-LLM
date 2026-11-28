"""The one place that imports NVIDIA Transformer Engine (lazily, so the package imports on a Mac)."""

from __future__ import annotations

import contextlib
import importlib
from types import ModuleType
from typing import Any

from hale_llm.quantization.low_precision_unavailable_error import LowPrecisionUnavailableError

_INSTALL_HINT = (
    "NVIDIA Transformer Engine is not importable. It needs Linux with CUDA: install it with "
    "`uv sync` on a CUDA machine (it is a Linux-only dependency in pyproject.toml), or "
    "`pip install --no-build-isolation transformer_engine[pytorch]`. "
    "Pick a torchao_* recipe or `none` on other machines."
)


class TransformerEngineApi:
    """Thin adapter over the parts of TE the converters use.

    The import happens on first use, never at module import time: TE only builds on Linux
    with CUDA, and the rest of ``hale_llm`` must stay importable everywhere.
    """

    def pytorch(self) -> ModuleType:
        """Return ``transformer_engine.pytorch`` or raise an actionable error."""
        return self._import("transformer_engine.pytorch")

    def recipes(self) -> ModuleType:
        """Return ``transformer_engine.common.recipe`` (DelayedScaling, MXFP8BlockScaling, ...)."""
        return self._import("transformer_engine.common.recipe")

    def autocast(self, recipe: Any) -> contextlib.AbstractContextManager:
        """Return TE's quantized-GEMM context for ``recipe``.

        TE 2.x renamed ``fp8_autocast(fp8_recipe=...)`` to ``autocast(recipe=...)`` and
        deprecated the old name; use the new one when present (no deprecation warning on
        every step) and fall back for older releases.
        """
        te = self.pytorch()
        if hasattr(te, "autocast"):
            return te.autocast(enabled=True, recipe=recipe)
        return te.fp8_autocast(enabled=True, fp8_recipe=recipe)

    @staticmethod
    def _import(name: str) -> ModuleType:
        try:
            return importlib.import_module(name)
        # OSError: TE is installed but its CUDA libraries fail to load (wrong driver / toolkit).
        except (ImportError, OSError) as error:
            raise LowPrecisionUnavailableError(
                f"{_INSTALL_HINT} (import of {name} failed: {error})"
            ) from error
