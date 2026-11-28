"""Decoder-only transformer whose middle layers are looped with the additive injection ``h_{t+1} = R(h_t + e)``."""

from __future__ import annotations

import torch
import torch.nn as nn

from hale_llm.dataloader.collate import register_collate
from hale_llm.models.models_autoregressive.model import collate_autoregressive
from hale_llm.models.models_looped_additive.variants import ALL_VARIANTS, LOOPED_ADDITIVE_VARIANT
from hale_llm.nn.looped_additive import AdditiveLoopedBackbone
from hale_llm.registry import register_variant

for _name in ALL_VARIANTS:
    register_collate(_name)(collate_autoregressive)


@register_variant(LOOPED_ADDITIVE_VARIANT)
class LoopedAdditiveAutoregressiveLM(nn.Module):
    """``prelude -> (h + e -> recurrent blocks) x T -> coda`` (see :class:`AdditiveLoopedBackbone`).

    The same wrapper as the Parcae variant (``models_looped``), so the two differ only in their backbone: next-token
    logits ``[B, S, V]`` out, the plain collate and sampler, and an optional ``"num_loops"`` in the batch to force a depth.
    """

    def __init__(self, vocab_size: int, cfg) -> None:
        super().__init__()
        self.backbone = AdditiveLoopedBackbone(vocab_size, cfg.model)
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
        )  # [B, S, V]

    @staticmethod
    def initial_loss_scale(cfg) -> float:
        """A fresh model's loss is about ``ln(vocab)`` (one next-token head)."""
        return 1.0
