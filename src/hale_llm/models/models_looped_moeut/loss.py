"""MoEUT's training loss: next-token cross-entropy plus its entropy balancing losses (README: ``loss + reg_loss``)."""

from __future__ import annotations

import torch

from hale_llm.losses import model_token_nll
from hale_llm.models.models_looped_moeut.variants import ALL_VARIANTS
from hale_llm.registry import register_loss


def moeut_loss(model, batch: dict) -> torch.Tensor:
    """``CE + gamma * L_ffn + delta * L_att`` while training, ``CE`` in evaluation.

    ``L_ffn`` and ``L_att`` are summed over the distinct layers by the backbone, each computed across every
    repetition of its layer (official ``MoEUT.forward``). They replace the DeepseekMoE auxiliary loss for this variant.
    gamma = ``model.moeut_ffn_entropy_reg`` (0.01), delta = ``model.moeut_att_entropy_reg`` (0.001).
    """
    # 1. The next-token loss.
    logits = model(batch)  # [B, S, V]
    next_token = model_token_nll(model, logits[:, :-1, :], batch["labels"][:, :-1], ignore_index=-100, reduction="mean")
    loss = next_token
    # 2. The balancing losses (zero outside training, where the backbone records no selections).
    backbone = model.backbone
    if model.training:
        cfg = model.cfg.model
        loss = loss + cfg.moeut_ffn_entropy_reg * backbone.ffn_balancing_loss
        loss = loss + cfg.moeut_att_entropy_reg * backbone.attention_balancing_loss
    # 3. The pieces, for the training log (the trainer reports ``ntp_loss`` as the cross-entropy).
    model.loss_parts = {
        "ntp_loss": next_token.detach(),
        "moeut_ffn_balancing_loss": backbone.ffn_balancing_loss.detach(),
        "moeut_attention_balancing_loss": backbone.attention_balancing_loss.detach(),
    }
    return loss


for _name in ALL_VARIANTS:
    register_loss(_name)(moeut_loss)
