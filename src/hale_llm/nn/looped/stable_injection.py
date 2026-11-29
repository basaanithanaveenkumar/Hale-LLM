"""The stable input injection of Parcae: ``A_bar * h + B_bar * e`` with ``A_bar`` always shrinking."""

from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F


class StableInjection(nn.Module):
    """Mixes the loop state ``h`` and the prelude output ``e`` into the input of the recurrent blocks.

    Why it exists. Parcae (Prairie et al., arXiv 2604.12946, Sec. 3-4.1) treats one loop as a small dynamical system::

        h_new = A_bar * h + B_bar * e + (what the transformer blocks add)

    If ``A_bar`` is allowed to grow the state, it blows up after a few loops. The condition for a stable loop is that
    the largest absolute eigenvalue of ``A_bar`` (the "spectral radius") is below 1. Plain addition ``h + e`` sits
    exactly at 1, and a free matrix on ``[h, e]`` can go above it. So Parcae builds ``A_bar`` so that it *cannot*::

        A     = -exp(log_A)          always negative, one number per channel
        Delta = softplus(delta_raw)  always positive (a learned step size)
        A_bar = exp(Delta * A)       always in (0, 1): the state is shrunk a little in every loop
        B_bar = Delta * B            B is a free [d, d] matrix

    ``A`` is diagonal, so ``A_bar`` is just a vector and its spectral radius is its largest entry. The paper does not say how
    ``Delta`` is kept positive; softplus (the choice Mamba makes) guarantees it for every value the optimizer can reach.

    Starting values (the paper gives none): ``log_A = 0`` so ``A = -1``, ``Delta`` set so that ``A_bar`` starts at
    ``decay_init``, and ``B = I`` so ``e`` passes through unchanged, only scaled by ``Delta``.
    """

    def __init__(self, d_model: int, decay_init: float = 0.5) -> None:
        super().__init__()
        if not 0.0 < decay_init < 1.0:
            raise ValueError(f"decay_init={decay_init} must be strictly between 0 and 1 (it is the initial A_bar)")
        # 1. log_A = 0, so A = -exp(0) = -1 for every channel.
        self.log_a = nn.Parameter(torch.zeros(d_model))
        # 2. We want exp(Delta * -1) = decay_init, so Delta = -ln(decay_init). The parameter stores the value *before*
        #    the softplus, so we invert it: softplus^-1(y) = ln(exp(y) - 1).
        delta_start = -math.log(decay_init)
        self.delta_raw = nn.Parameter(torch.full((d_model,), math.log(math.expm1(delta_start))))
        # 3. B starts as the identity.
        self.input_matrix = nn.Parameter(torch.eye(d_model))

    def delta(self) -> torch.Tensor:
        """The learned step size ``Delta``, ``[d]``, always positive."""
        return F.softplus(self.delta_raw)

    def state_decay(self) -> torch.Tensor:
        """``A_bar = exp(Delta * A)`` as a vector ``[d]``, every entry in (0, 1]."""
        return torch.exp(self.delta() * -torch.exp(self.log_a))

    def input_gain(self) -> torch.Tensor:
        """``B_bar = Delta * B``, ``[d, d]``: row ``i`` of ``B`` scaled by ``Delta_i``."""
        return self.delta()[:, None] * self.input_matrix

    def spectral_radius(self) -> torch.Tensor:
        """``rho(A_bar)``: the largest entry of the diagonal ``A_bar``. Below 1 by construction."""
        return self.state_decay().max()

    def forward(self, state: torch.Tensor, prelude_output: torch.Tensor) -> torch.Tensor:
        """``A_bar * state + B_bar * prelude_output``; both inputs and the result are ``[B, S, d]``."""
        # 1. Shrink the old state, channel by channel.
        carried = self.state_decay() * state  # [B, S, d]
        # 2. Mix the prelude output with B_bar: out[i] = sum_j B_bar[i, j] * e[j].
        injected = prelude_output @ self.input_gain().t()  # [B, S, d]
        return carried + injected
