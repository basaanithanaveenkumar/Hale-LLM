"""Next-token loss plus the MoE balancing loss of EVERY gradient loop (not only the last one)."""

from __future__ import annotations

import torch

from hale_llm.losses import model_token_nll
from hale_llm.models.models_looped_additive.variants import ALL_VARIANTS
from hale_llm.registry import register_loss


def looped_additive_loss(model, batch: dict) -> torch.Tensor:
    """Next-token cross-entropy, plus ``moe_aux_loss_coef * backbone.moe_balance_loss`` while training an MoE trunk.

    The plain ``autoregressive_loss`` reads ``auxiliary_loss(model)``, which sees only the last loop's routing of the
    recurrent experts (``DeepseekMoE`` overwrites its loss on every call). The backbone accumulates the loss over the
    gradient loops itself (see :class:`AdditiveLoopedBackbone`), so it is read from there instead.
    """
    # 1. Logits for every position, from the looped forward pass (which also sets the balancing loss).
    logits = model(batch)  # [B, S, V]
    # 2. Next-token loss: position t predicts labels[t]; the last position has no target.
    loss = model_token_nll(
        model,
        logits[:, :-1, :],
        batch["labels"][:, :-1],
        ignore_index=-100,
        reduction="mean",
    )
    # 3. MoE balancing, only while training (the layers report zero otherwise).
    if model.training and model.uses_moe:
        loss = loss + model.cfg.model.moe_aux_loss_coef * model.backbone.moe_balance_loss
    return loss


for _name in ALL_VARIANTS:
    register_loss(_name)(looped_additive_loss)
