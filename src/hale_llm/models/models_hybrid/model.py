"""Decoder-only transformer with parallel MoE + looped layers in the middle."""

from __future__ import annotations

import torch
from torch import nn

from hale_llm.dataloader.collate import register_collate
from hale_llm.models.models_autoregressive.model import collate_autoregressive
from hale_llm.models.models_hybrid.variants import HYBRID_VARIANT
from hale_llm.nn.hybrid import HybridBackbone
from hale_llm.registry import register_variant

register_collate(HYBRID_VARIANT)(collate_autoregressive)


@register_variant(HYBRID_VARIANT)
class HybridAutoregressiveLM(nn.Module):
    """Next-token model over :class:`HybridBackbone`.

    It returns logits ``[B, S, V]``, so data, metrics and generation are those of the plain autoregressive model.
    ``batch["num_loops"]`` (optional) runs the looped branches at another depth than the configured one.
    """

    def __init__(self, vocab_size: int, cfg) -> None:
        super().__init__()
        self.backbone = HybridBackbone(vocab_size, cfg.model)
        self.vocab_size = vocab_size
        self.cfg = cfg
        self.uses_moe = True  # every parallel layer has an MoE branch
        self.loss_parts: dict[str, torch.Tensor] = {}  # pieces of the loss the trainer logs

    def forward(self, batch: dict) -> torch.Tensor:
        """``batch["input_ids"]`` ``[B, S]`` to logits ``[B, S, V]``."""
        return self.backbone(
            batch["input_ids"],
            attention_mask=batch.get("attention_mask"),
            document_ids=batch.get("document_ids"),  # present only when model.document_masking is on
            num_loops=batch.get("num_loops"),
        )

    @staticmethod
    def initial_loss_scale(cfg) -> float:
        """A fresh model's loss is about ``ln(vocab)`` (one next-token head)."""
        return 1.0
