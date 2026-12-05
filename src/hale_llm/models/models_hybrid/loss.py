"""Loss of the hybrid model: next-token loss plus the MoE load-balancing loss."""

from __future__ import annotations

import torch

from hale_llm.models.models_hybrid.variants import HYBRID_VARIANT
from hale_llm.models.models_looped.loss import looped_loss
from hale_llm.registry import register_loss


@register_loss(HYBRID_VARIANT)
def hybrid_loss(model, batch: dict) -> torch.Tensor:
    """The same sum as the looped model's loss: the backbone has already collected the balancing term.

    It also reports the balancing loss per MoE layer (1.0 = even routing). Only some layers here are MoE, so the
    trainer's default of dividing by ``n_layers`` would under-report it.
    """
    loss = looped_loss(model, batch)
    if model.training:
        model.loss_parts = {"moe_balance_loss": model.backbone.moe_balance_loss.detach() / model.backbone.n_moe_layers}
    return loss
