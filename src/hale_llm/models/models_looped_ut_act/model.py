"""Decoder-only Universal Transformer with Adaptive Computation Time (one shared block, per-position halting)."""

from __future__ import annotations

import torch
import torch.nn as nn

from hale_llm.dataloader.collate import register_collate
from hale_llm.models.models_autoregressive.model import collate_autoregressive
from hale_llm.models.models_looped_ut_act.variants import ALL_VARIANTS, UT_ACT_VARIANT
from hale_llm.nn.looped_ut_act import UniversalTransformerACTBackbone
from hale_llm.registry import register_variant

for _name in ALL_VARIANTS:
    register_collate(_name)(collate_autoregressive)


@register_variant(UT_ACT_VARIANT)
class UniversalTransformerACTLM(nn.Module):
    """Next-token logits ``[B, S, V]`` from :class:`UniversalTransformerACTBackbone`.

    Data collation and generation are the plain autoregressive ones. The loss (``loss.py``) adds the ACT ponder loss
    and the MoE balancing loss accumulated over every step.
    """

    def __init__(self, vocab_size: int, cfg) -> None:
        super().__init__()
        self.backbone = UniversalTransformerACTBackbone(vocab_size, cfg.model)
        self.vocab_size = vocab_size
        self.cfg = cfg
        self.uses_moe = cfg.model.ffn_type == "moe"

    def forward(self, batch: dict) -> torch.Tensor:
        return self.backbone(
            batch["input_ids"],
            attention_mask=batch.get("attention_mask"),
            document_ids=batch.get("document_ids"),  # present only when model.document_masking is on
        )

    @staticmethod
    def initial_loss_scale(cfg) -> float:
        """A fresh model's loss is about ``ln(vocab)`` (one next-token head)."""
        return 1.0
