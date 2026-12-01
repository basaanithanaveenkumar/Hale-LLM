"""One trained run and the checkpoint chosen to represent it."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RunCheckpoint:
    """A run's name (``deepseek_d1``, ``offset_d4_sum``, ...), its best checkpoint file and that file's loss."""

    name: str
    path: Path
    loss: float
