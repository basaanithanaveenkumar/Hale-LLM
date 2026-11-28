"""Training loss of the Fully Looped Transformer: next-token loss over the supervised loops, plus MoE balancing."""

from __future__ import annotations

import torch

from hale_llm.losses import model_token_nll
from hale_llm.models.models_looped_fully_looped.variants import ALL_VARIANTS
from hale_llm.registry import register_loss


def fully_looped_loss(model, batch: dict) -> torch.Tensor:
    """Mean next-token loss over the supervised loops (``torch.mean(torch.stack(loss_list))`` in the official
    ``scripts/base_train.py``), plus ``moe_aux_loss_coef`` times the balancing loss averaged over ALL loops.

    With the default ``fully_looped_supervised_loops: end`` (the paper's setting) this is the plain next-token loss of
    the last loop. In evaluation only the last loop is read.
    """
    # 1. One next-token loss per supervised loop, each averaged over the real tokens.
    targets = batch["labels"][:, :-1]  # [B, S-1]
    per_loop = [
        model_token_nll(model, logits[:, :-1, :], targets, ignore_index=-100, reduction="mean")
        for logits in model.supervised_logits(batch)
    ]  # n_supervised x scalar
    loss = torch.stack(per_loop).mean()  # scalar

    # 2. The balancing loss the backbone collected after every loop (DeepseekMoE alone would keep only the last one).
    if model.training and getattr(model, "uses_moe", False):
        loss = loss + model.cfg.model.moe_aux_loss_coef * model.backbone.moe_balance_loss
    return loss


for _name in ALL_VARIANTS:
    register_loss(_name)(fully_looped_loss)
