"""The per-step exit gate of Ouro: one linear unit on the hidden state."""

from __future__ import annotations

import torch
from torch import nn


class ExitGate(nn.Module):
    """``h_t [.., D] -> gate logit [..]``; the exit probability is ``lambda_t = sigmoid(logit)``.

    Paper Sec. 3.2: ``lambda_t(x) = sigma(Linear_phi(h^(t)))``. Official code: ``self.early_exit_gate = nn.Linear(hidden, 1)``
    (with a bias), applied to the *normed* output of every recurrent step, the same weights at every step. The module
    returns the logit, not the probability, so the losses can use ``logsigmoid`` (exact and stable in both tails).
    The module is named ``gate`` in the backbone so the optimizer keeps it on AdamW, like the MoE routers.
    The logits are returned in float32: under bf16 autocast the linear layer outputs bf16, and the exit distribution
    (log-sigmoid, cumulative sums, the CDF compared with ``q``) needs full precision to sum to 1.
    """

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.proj = nn.Linear(d_model, 1)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """``[..., D]`` hidden states to ``[...]`` gate logits."""
        return self.proj(hidden).squeeze(-1).float()  # [...], float32 even under autocast
