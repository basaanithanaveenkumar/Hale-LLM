"""The ACT halting head of TRM (the official ``q_head``)."""

from __future__ import annotations

import torch
from torch import nn


class HaltingHead(nn.Module):
    """``q_halt = w . y + b``, one logit per position; ``q_halt > 0`` means "this answer is already correct, stop".

    The code's ``q_head`` is ``Linear(d, 2)`` (halt and continue). With ``no_ACT_continue: True`` (TRM's default and the
    paper, Sec. 4.6) the continue logit is never used, so only the halt output is kept here. Initialised as in the code:
    zero weight, bias -5, so halting starts "almost never".

    The layer is called ``gate`` so the optimizer's parameter grouping keeps this ``[1, d]`` matrix on AdamW, like the
    MoE router gates (it is not a hidden transform for Muon).
    """

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.gate = nn.Linear(d_model, 1)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Zero weight, bias -5 (official code, "Init Q to (almost) zero for faster learning during bootstrapping")."""
        with torch.no_grad():
            self.gate.weight.zero_()
            self.gate.bias.fill_(-5.0)

    def forward(self, answer: torch.Tensor) -> torch.Tensor:
        """``answer`` (the state y) ``[B, S, D]`` to halt logits ``[B, S]`` in float32."""
        return self.gate(answer).squeeze(-1).float()  # [B, S]
