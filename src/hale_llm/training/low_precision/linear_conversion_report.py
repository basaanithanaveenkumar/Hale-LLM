"""What the low-precision converter did to a model."""

from __future__ import annotations

from dataclasses import dataclass, field

from torch import nn


@dataclass
class LinearConversionReport:
    """``converted``: name -> new module. ``skipped``: name -> why it stayed in high precision."""

    converted: dict[str, nn.Module] = field(default_factory=dict)
    skipped: dict[str, str] = field(default_factory=dict)
