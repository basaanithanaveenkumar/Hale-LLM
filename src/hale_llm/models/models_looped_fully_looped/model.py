"""Decoder-only transformer whose whole stack is looped (Fully Looped Transformer, arXiv 2605.18797)."""

from __future__ import annotations

import torch
import torch.nn as nn

from hale_llm.dataloader.collate import register_collate
from hale_llm.models.models_autoregressive.model import collate_autoregressive
from hale_llm.models.models_looped_fully_looped.variants import ALL_VARIANTS, FULLY_LOOPED_VARIANT
from hale_llm.nn.looped_fully_looped import FullyLoopedBackbone
from hale_llm.registry import register_variant

for _name in ALL_VARIANTS:
    register_collate(_name)(collate_autoregressive)


@register_variant(FULLY_LOOPED_VARIANT)
class FullyLoopedAutoregressiveLM(nn.Module):
    """``(all n_layers blocks) x K`` with Attention Injection from the second loop on (see :class:`FullyLoopedBackbone`).

    ``forward`` returns the last loop's next-token logits ``[B, S, V]``, so evaluation, metrics and the plain
    autoregressive sampler work unchanged. :meth:`supervised_logits` returns the logits of every loop the training
    loss reads (``model.fully_looped_supervised_loops``). An optional ``"num_loops"`` in the batch runs another depth,
    e.g. to measure how the loss changes with more or fewer loops at test time.
    """

    def __init__(self, vocab_size: int, cfg) -> None:
        super().__init__()
        self.backbone = FullyLoopedBackbone(vocab_size, cfg.model)
        self.vocab_size = vocab_size
        self.cfg = cfg
        self.uses_moe = cfg.model.ffn_type == "moe"

    def supervised_logits(self, batch: dict) -> list[torch.Tensor]:
        """Logits ``[B, S, V]`` of each supervised loop, the last loop last (only the last one in evaluation)."""
        hidden_per_loop = self.backbone.encode_loops(
            batch["input_ids"],
            attention_mask=batch.get("attention_mask"),
            document_ids=batch.get("document_ids"),  # present only when model.document_masking is on
            num_loops=batch.get("num_loops"),
        )
        return [self.backbone.lm_head(hidden) for hidden in hidden_per_loop]

    def forward(self, batch: dict) -> torch.Tensor:
        return self.backbone(
            batch["input_ids"],
            attention_mask=batch.get("attention_mask"),
            document_ids=batch.get("document_ids"),
            num_loops=batch.get("num_loops"),
        )

    @staticmethod
    def initial_loss_scale(cfg) -> float:
        """A fresh model's loss is about ``ln(vocab)`` (one next-token head)."""
        return 1.0
