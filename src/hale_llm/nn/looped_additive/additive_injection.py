"""The additive input injection of a looped transformer: ``u = h + e``."""

from __future__ import annotations

import torch
from torch import nn


class AdditiveInjection(nn.Module):
    """Adds the prelude output ``e`` to the recurrent state ``h``. It has no parameters.

    This is the "addition" injection that Parcae (arXiv 2604.12946, Sec. 2.1 and Table 1) uses as its baseline:
    ``h_{t+1} = R(h_t + e)``, i.e. ``A_bar = I`` and ``B_bar = I``. The spectral radius ``rho(A_bar)`` is exactly 1, so
    the linearised system is only *marginally* stable: nothing in the injection makes the state contract. The official
    code of Yang et al. 2023 (github.com/Leiay/looped_transformer, ``scripts/models.py``,
    ``TransformerModelLooped.f``: ``self._backbone(inputs_embeds=output + embeds)``) and the ``injection_type == "add"``
    branch of Geiping et al. 2025 (github.com/seal-rg/recurrent-pretraining, ``recpre/model_dynamic.py``,
    ``core_block_forward``: ``x = x + input_embeds``) do the same thing.

    It has the same call signature as Parcae's ``StableInjection``, so ``LoopedBackbone`` can use it in its place.
    """

    def forward(self, state: torch.Tensor, prelude_output: torch.Tensor) -> torch.Tensor:
        """``state + prelude_output``; both inputs and the result are ``[B, S, d]``."""
        return state + prelude_output  # [B, S, d]
