"""STARS' random loop sampling: one depth per batch from a rounded, clipped log-normal."""

from __future__ import annotations

import math

import torch


class LogNormalDepthSampler:
    """``T = clip(round(LogNormal(mu, sigma)), t_min, t_max)``, the same ``T`` for every sequence of the batch.

    This is ``sample_random_loops`` of the official code (``train_addition/train.py`` and
    ``ouro_experiment/train_large.py``): ``np.random.lognormal(mu, sigma)``, ``np.round``, then clipped. It is drawn once
    per forward pass, so a whole batch shares one depth. ``torch.round`` rounds halves to even like ``np.round``.
    ``mean_recurrence`` (the distribution's mean, ``exp(mu + sigma^2 / 2)``) is reported for logging only.
    """

    def __init__(self, mu: float, sigma: float, t_min: int = 1, t_max: int = 16) -> None:
        if sigma <= 0:
            raise ValueError(f"sigma={sigma} must be positive")
        if not 1 <= t_min <= t_max:
            raise ValueError(f"need 1 <= t_min={t_min} <= t_max={t_max}")
        self.mu, self.sigma, self.t_min, self.t_max = mu, sigma, t_min, t_max
        self.mean_recurrence = math.exp(mu + sigma**2 / 2)

    def sample(self, batch_size: int, device: torch.device | str = "cpu") -> torch.Tensor:
        """``[B]`` int64, every entry the same depth in ``[t_min, t_max]``."""
        # Drawn on the CPU with the global generator (so torch.manual_seed controls it), then moved.
        draw = torch.empty(()).log_normal_(self.mu, self.sigma)
        depth = int(torch.round(draw).clamp(self.t_min, self.t_max))
        return torch.full((batch_size,), depth, dtype=torch.long, device=device)
