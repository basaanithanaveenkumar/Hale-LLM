"""The single tiny network TRM uses for both the latent update and the answer update."""

from __future__ import annotations

import torch
from torch import nn

from hale_llm.nn.looped_trm.post_norm_block import PostNormBlock
from hale_llm.nn.positional.positional_encoding import PositionalEncoding


class TinyRecursiveNetwork(nn.Module):
    """``net(state, injection) = blocks(state + injection)`` (official ``TinyRecursiveReasoningModel_ACTV1ReasoningModule``).

    TRM calls the same network as ``z = net(z, x + y)`` (latent update) and ``y = net(y, z)`` (answer update): the inputs
    are summed (paper Sec. 4.3, ``z <- f(x + y + z)``, ``y <- f(y + z)``), so whether ``x`` is present tells the network
    which of the two updates it is doing.
    """

    def __init__(self, model_cfg, positional: PositionalEncoding | None) -> None:
        super().__init__()
        self.layers = nn.ModuleList(PostNormBlock(model_cfg, positional) for _ in range(model_cfg.n_layers))

    def forward(self, state: torch.Tensor, injection: torch.Tensor, mask_args: tuple) -> torch.Tensor:
        """``state`` and ``injection`` ``[B, S, D]`` to the new state ``[B, S, D]``; ``mask_args`` = (positions, padding, documents)."""
        hidden = state + injection  # [B, S, D]
        for block in self.layers:
            hidden = block(hidden, *mask_args)  # [B, S, D]
        return hidden
