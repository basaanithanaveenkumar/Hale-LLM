"""The default converter: leave the model as it is."""

from __future__ import annotations

from torch import nn

from hale_llm.quantization.low_precision_converter import LowPrecisionConverter
from hale_llm.quantization.registry import register_low_precision


@register_low_precision("none")
class NoLowPrecision(LowPrecisionConverter):
    """Null object, so the trainer needs no ``if low_precision`` branches."""

    def __init__(self, skip_modules: list[str] | None = None, **_options) -> None:
        self.skip_modules = skip_modules or []

    def check_supported(self, device: str) -> None:
        """Runs everywhere."""

    def convert(self, model: nn.Module) -> nn.Module:
        """Return the model unchanged."""
        return model
