"""The per-position halting probability of ACT."""

from __future__ import annotations

import math

import torch
from torch import nn


class HaltingUnit(nn.Module):
    """``p = sigmoid(w . x + b)`` per position: ``[B, S, d] -> [B, S]``.

    tensor2tensor ``universal_transformer_act``: ``common_layers.dense(state, 1, activation=tf.nn.sigmoid,
    use_bias=True, bias_initializer=constant(act_halting_bias_init))`` on the step-preprocessed state. Graves (2016,
    Eq. 6) uses the same sigmoidal halting unit.

    The kernel is a ``[d]`` vector here rather than a ``[1, d]`` Linear so that it stays 1-D (AdamW, not Muon, in our
    optimizer grouping). It is initialised like t2t's default ``uniform_unit_scaling`` initializer (gain 1):
    ``U(-sqrt(3/d), sqrt(3/d))``. The halting probability is computed in float32, as t2t's bookkeeping is float32.
    """

    def __init__(self, d_model: int, bias_init: float = 1.0) -> None:
        super().__init__()
        limit = math.sqrt(3.0 / d_model)
        self.weight = nn.Parameter(torch.empty(d_model).uniform_(-limit, limit))
        self.bias = nn.Parameter(torch.tensor(float(bias_init)))

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Halting probability ``[B, S]`` in (0, 1) for the state ``[B, S, d]``."""
        logits = state.float() @ self.weight.float() + self.bias.float()  # [B, S]
        return torch.sigmoid(logits)  # [B, S]
