"""Relaxed Recursive Transformer language model (Bae et al., arXiv 2410.20672) on the HALE-LLM blocks."""

from __future__ import annotations

import torch
import torch.nn as nn

from hale_llm.dataloader.collate import register_collate
from hale_llm.models.models_autoregressive.model import collate_autoregressive
from hale_llm.models.models_looped_relaxed.variants import ALL_VARIANTS, RELAXED_VARIANT
from hale_llm.nn.looped_relaxed import RelaxedRecursiveBackbone
from hale_llm.registry import register_variant

for _name in ALL_VARIANTS:
    register_collate(_name)(collate_autoregressive)


@register_variant(RELAXED_VARIANT)
class RelaxedRecursiveLM(nn.Module):
    """``n_layers`` shared blocks looped ``relaxed_num_loops`` times, each depth with its own LoRA delta.

    See :class:`RelaxedRecursiveBackbone`. Data, sampler and metrics are the plain autoregressive ones: the model returns
    next-token logits ``[B, S, V]``. ``ffn_type: moe`` (the config default here) or ``mlp`` (dense, as in the paper).
    """

    def __init__(self, vocab_size: int, cfg) -> None:
        super().__init__()
        self.backbone = RelaxedRecursiveBackbone(vocab_size, cfg.model)
        self.vocab_size = vocab_size
        self.cfg = cfg
        self.uses_moe = cfg.model.ffn_type == "moe"

    def forward(self, batch: dict) -> torch.Tensor:
        return self.backbone(
            batch["input_ids"],
            attention_mask=batch.get("attention_mask"),
            document_ids=batch.get("document_ids"),  # present only when model.document_masking is on
        )

    @property
    def moe_balance_loss(self) -> torch.Tensor | None:
        """The MoE balancing loss of the last forward pass, summed over blocks and averaged over loops."""
        return self.backbone.moe_balance_loss

    @staticmethod
    def initial_loss_scale(cfg) -> float:
        """A fresh model's loss is about ``ln(vocab)`` (one next-token head)."""
        return 1.0
