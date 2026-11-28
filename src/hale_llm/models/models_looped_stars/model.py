"""Parcae's looped language model with the STARS Jacobian penalty (arXiv 2605.26733)."""

from __future__ import annotations

import torch
import torch.nn as nn

from hale_llm.dataloader.collate import register_collate
from hale_llm.models.models_autoregressive.model import collate_autoregressive
from hale_llm.models.models_looped_stars.variants import ALL_VARIANTS, STARS_VARIANT
from hale_llm.nn.looped_stars import StarsLoopedBackbone
from hale_llm.registry import register_variant

for _name in ALL_VARIANTS:
    register_collate(_name)(collate_autoregressive)


@register_variant(STARS_VARIANT)
class StarsLoopedAutoregressiveLM(nn.Module):
    """The Parcae model (``autoregressive_moe_looped``) on a :class:`StarsLoopedBackbone`.

    ``forward`` returns next-token logits ``[B, S, V]`` like every variant; while training, the backbone also leaves
    ``jacobian_penalty`` and ``moe_balance_loss`` for the loss. The trainer calls :meth:`set_training_progress`, which
    switches the penalty on once ``stars_start_fraction`` of the steps are done (on by default, for callers that never
    report progress).
    """

    def __init__(self, vocab_size: int, cfg) -> None:
        super().__init__()
        # torch.compile has no double backward, which the penalty needs (create_graph=True): fail here, not mid-step.
        if cfg.model.stars_coef > 0 and cfg.train.lean.compile:
            raise ValueError(
                "train.lean.compile cannot be used with the STARS penalty (model.stars_coef > 0): torch.compile does "
                "not support double backward. Set train.lean.compile: false, or model.stars_coef: 0."
            )
        self.backbone = StarsLoopedBackbone(vocab_size, cfg.model)
        self.vocab_size = vocab_size
        self.cfg = cfg
        self.uses_moe = cfg.model.ffn_type == "moe"
        # The pieces of the last training loss (detached); the trainer logs them, and "ntp_loss" as train/ce_loss.
        self.loss_parts: dict[str, torch.Tensor] = {}

    def forward(self, batch: dict) -> torch.Tensor:
        return self.backbone(
            batch["input_ids"],
            attention_mask=batch.get("attention_mask"),
            document_ids=batch.get("document_ids"),  # present only when model.document_masking is on
            num_loops=batch.get("num_loops"),
        )

    def set_training_progress(self, progress: float) -> None:
        """Called by the trainer before every step with ``step / total_steps``: the penalty starts at ``stars_start_fraction``.

        The official code adds the penalty only for ``step > warmup_steps`` (2000 of 10000 steps).
        """
        self.backbone.penalty_active = progress >= self.cfg.model.stars_start_fraction

    @staticmethod
    def initial_loss_scale(cfg) -> float:
        """A fresh model's loss is about ``ln(vocab)`` (one next-token head)."""
        return 1.0
