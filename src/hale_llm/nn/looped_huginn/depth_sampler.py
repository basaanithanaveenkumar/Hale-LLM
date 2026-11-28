"""How many times Huginn's recurrent core runs in one training step, and how many of those runs get a gradient."""

from __future__ import annotations

import math

import torch

SAMPLING_MODES = ("lognormal_poisson", "fixed")


class LogNormalPoissonDepthSampler:
    """Draws ``(n, k)``: ``n`` loops without gradient followed by ``k`` loops with gradient.

    Paper (Geiping et al. 2025, Eq. 1-2): with mean recurrence ``r_bar`` and ``sigma = 1/2``::

        tau ~ N( log(r_bar) - sigma^2 / 2, sigma )
        r   ~ Poisson( exp(tau) ) + 1

    so ``E[r] = r_bar + 1`` and the tail is heavy (occasionally many more loops). Only the last ``k`` of the ``r`` loops
    are backpropagated (Sec. 3.3, ``k = 8`` for ``r_bar = 32``).

    This follows the official sampler exactly (``randomized_iteration_sampler``, scheme ``poisson-lognormal-filling``,
    the one the released model was trained with; ``recpre/model_dynamic.py`` and ``raven_modeling_minimal.py``)::

        t, s = max(r_bar - k, 0), k
        rate = LogNormal( log(t + s) - sigma^2 / 2, sigma )
        p    = Poisson(rate) + 1
        n    = max(p - s, 0)          loops without gradient
        k'   = min(s, p)              loops with gradient (fewer than k when the draw is short)

    ONE depth per call, i.e. per (micro-)batch, as in their code ("locked-step sampling", Sec. 4.1); there is no
    per-sequence sampling. The draw uses torch's global CPU generator (as ``raven_modeling_minimal.py`` does), so
    ``torch.manual_seed`` makes it reproducible. (``recpre`` instead reseeds from the step counter so that a resumed run
    redraws the same depths; not done here because the trainer already restores the RNG state with the checkpoint, and
    not needed for correctness.)

    ``"fixed"`` (their scheme ``fixed``): ``n = max(r_bar - k, 0)``, ``k' = k`` every step (for tests and ablations).
    """

    def __init__(
        self, mean_recurrence: int, backprop_depth: int, mode: str = "lognormal_poisson", sigma: float = 0.5
    ) -> None:
        if mean_recurrence < 1 or backprop_depth < 1:
            raise ValueError(f"mean_recurrence={mean_recurrence} and backprop_depth={backprop_depth} must be at least 1")
        if mode not in SAMPLING_MODES:
            raise ValueError(f"mode={mode!r} must be one of {SAMPLING_MODES}")
        if sigma <= 0:
            raise ValueError(f"sigma={sigma} must be positive")
        self.mean_recurrence = mean_recurrence
        self.backprop_depth = backprop_depth
        self.mode = mode
        self.sigma = sigma

    def sample(self) -> tuple[int, int]:
        """``(n_without_grad, n_with_grad)`` for this step; ``n_with_grad`` is at least 1."""
        no_grad_mean = max(self.mean_recurrence - self.backprop_depth, 0)  # t
        with_grad = self.backprop_depth  # s
        if self.mode == "fixed":
            return no_grad_mean, with_grad
        # 1. A log-normal rate whose mean is t + s (the -sigma^2/2 shift corrects the log-normal's mean).
        mu = math.log(no_grad_mean + with_grad) - self.sigma**2 / 2
        rate = torch.zeros(1, device="cpu").log_normal_(mean=mu, std=self.sigma)  # [1]
        # 2. The total number of loops, at least 1.
        total = int(torch.poisson(rate).item()) + 1
        # 3. The last min(s, total) loops get a gradient, the ones before do not.
        return max(total - with_grad, 0), min(with_grad, total)

    def split(self, total: int) -> tuple[int, int]:
        """``(n_without_grad, n_with_grad)`` for a forced number of loops ``total`` (the gradient covers the last ``k``)."""
        if total < 1:
            raise ValueError(f"total={total} loops must be at least 1")
        with_grad = min(self.backprop_depth, total)
        return total - with_grad, with_grad
