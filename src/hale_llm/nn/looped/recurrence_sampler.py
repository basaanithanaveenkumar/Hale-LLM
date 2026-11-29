"""How many times each sequence loops during training."""

from __future__ import annotations

import math

import torch

SAMPLING_MODES = ("poisson", "fixed")


class RecurrenceSampler:
    """Draws the loop count ``T`` of every sequence, and knows how many of the last loops get a gradient.

    Following Parcae (Sec. 2.1, 4.2, Algorithms 2 and 4):

    * ``T`` is drawn **per sequence**, not once per batch. Averaging over several depths in one batch gives a
      better estimate of the training objective and the paper found it removes loss spikes.
    * The distribution depends on ``mu_rec`` alone: ``T`` is drawn first, and only afterwards is the backward pass
      cut to the last ``mu_bwd`` loops. (Making the draw depend on ``mu_bwd`` hurt extrapolation in the paper.)
    * ``mu_bwd`` defaults to ``ceil(mu_rec / 2)``.

    Modes:

    * ``"poisson"``: ``T ~ Poisson(mu_rec)``, then raised to at least 1. A draw of 0 would skip the recurrent blocks
      entirely. The paper does not say how it avoids that; it happens with probability ``exp(-mu_rec)``
      (about 3 in 10,000 for ``mu_rec = 8``). The official code clamps to 1 as well.
    * ``"fixed"``: ``T = mu_rec`` for everyone (tests and ablations).
    """

    def __init__(self, mean_recurrence: int, mean_backprop: int | None = None, mode: str = "poisson") -> None:
        if mean_recurrence < 1:
            raise ValueError(f"mean_recurrence={mean_recurrence} must be at least 1")
        if mode not in SAMPLING_MODES:
            raise ValueError(f"mode={mode!r} must be one of {SAMPLING_MODES}")
        self.mean_recurrence = mean_recurrence
        self.mean_backprop = mean_backprop if mean_backprop is not None else math.ceil(mean_recurrence / 2)
        if self.mean_backprop < 1:
            raise ValueError(f"mean_backprop={self.mean_backprop} must be at least 1")
        self.mode = mode

    def sample(self, batch_size: int, device: torch.device | str = "cpu") -> torch.Tensor:
        """The loop count of each of ``batch_size`` sequences, ``[B]`` int64, every entry at least 1."""
        if self.mode == "fixed":
            depths = torch.full((batch_size,), self.mean_recurrence, dtype=torch.long)
        else:
            # Drawn on the CPU with the global generator, so torch.manual_seed controls it; then moved to the device.
            rates = torch.full((batch_size,), float(self.mean_recurrence))
            depths = torch.poisson(rates).long().clamp_min(1)
        return depths.to(device)
