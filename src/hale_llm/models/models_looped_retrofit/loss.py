"""The retrofit's loss is the plain next-token loss, for evaluation only: the variant is training-free."""

from __future__ import annotations

import torch

from hale_llm.models.models_autoregressive.loss import autoregressive_loss
from hale_llm.models.models_looped_retrofit.variants import ALL_VARIANTS, RETROFIT_VARIANT
from hale_llm.registry import register_loss


def retrofit_loss(model, batch: dict) -> torch.Tensor:
    """Next-token loss (perplexity, bits per token); refuses to be the loss of a training step.

    A training step is recognised as the model in training mode with gradients enabled: the evaluator runs under
    ``torch.no_grad`` in eval mode, the trainer does neither.
    """
    if model.training and torch.is_grad_enabled():
        raise RuntimeError(
            f"variant {RETROFIT_VARIANT} is training-free: it re-runs blocks of an already trained checkpoint at "
            "inference. Train the plain model (autoregressive or autoregressive_moe), then evaluate or sample the retrofit."
        )
    return autoregressive_loss(model, batch)


for _name in ALL_VARIANTS:
    register_loss(_name)(retrofit_loss)
