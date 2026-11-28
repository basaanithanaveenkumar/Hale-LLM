"""Decoder-only language model with Huginn's recurrent-depth core."""

from __future__ import annotations

import torch
import torch.nn as nn

from hale_llm.dataloader.collate import register_collate
from hale_llm.models.models_autoregressive.model import collate_autoregressive
from hale_llm.models.models_looped_huginn.variants import ALL_VARIANTS, HUGINN_VARIANT
from hale_llm.nn.looped_huginn import HuginnBackbone
from hale_llm.registry import register_variant

for _name in ALL_VARIANTS:
    register_collate(_name)(collate_autoregressive)


@register_variant(HUGINN_VARIANT)
class HuginnAutoregressiveLM(nn.Module):
    """``prelude -> (adapter + recurrent sandwich blocks) x r -> coda`` (see :class:`HuginnBackbone`).

    Returns next-token logits ``[B, S, V]``, so data collation, evaluation, metrics and generation are the plain
    autoregressive ones. The batch may carry ``"num_loops"`` to run a different number of loops than configured, e.g.
    to measure how the loss changes with more test-time compute.
    """

    def __init__(self, vocab_size: int, cfg) -> None:
        super().__init__()
        self.backbone = HuginnBackbone(vocab_size, cfg.model)
        self.vocab_size = vocab_size
        self.cfg = cfg
        self.uses_moe = cfg.model.ffn_type == "moe"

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
