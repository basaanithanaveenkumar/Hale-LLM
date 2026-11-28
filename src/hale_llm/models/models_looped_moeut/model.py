"""MoEUT language model: a grouped universal transformer with sigma-MoE and SwitchHead (arXiv 2405.16039)."""

from __future__ import annotations

import torch
import torch.nn as nn

from hale_llm.dataloader.collate import register_collate
from hale_llm.models.models_autoregressive.model import collate_autoregressive
from hale_llm.models.models_looped_moeut.variants import ALL_VARIANTS, MOEUT_VARIANT
from hale_llm.nn.looped_moeut import MoEUTBackbone, SigmaMoE, SwitchHeadAttention
from hale_llm.registry import register_variant

for _name in ALL_VARIANTS:
    register_collate(_name)(collate_autoregressive)


@register_variant(MOEUT_VARIANT)
class MoEUTLanguageModel(nn.Module):
    """``(layer_1 .. layer_G) x n_layers/G`` with peri-layernorm (see :class:`MoEUTBackbone`).

    ``model.ffn_type: moe`` is MoEUT (sigma-MoE + SwitchHead); ``mlp`` is the dense grouped universal transformer.
    The model returns next-token logits ``[B, S, V]``, so collation, evaluation and generation are the plain
    autoregressive ones. The loss (:func:`moeut_loss`) adds MoEUT's own entropy balancing loss.

    ``uses_moe`` stays ``False`` on purpose: the trainer reads it to subtract the DeepseekMoE balancing loss, which this
    model does not have. The loss reports the plain next-token loss in ``loss_parts["ntp_loss"]`` instead.
    """

    uses_moe = False

    def __init__(self, vocab_size: int, cfg) -> None:
        super().__init__()
        self.backbone = MoEUTBackbone(vocab_size, cfg.model)
        self.vocab_size = vocab_size
        self.cfg = cfg
        self.loss_parts: dict[str, torch.Tensor] = {}

    def forward(self, batch: dict) -> torch.Tensor:
        return self.backbone(
            batch["input_ids"],
            attention_mask=batch.get("attention_mask"),
            document_ids=batch.get("document_ids"),  # present only when model.document_masking is on
        )

    def active_parameter_count(self) -> int:
        """Parameters touched per token, shared layers counted once: all, minus the expert matrices a token skips.

        Not a FLOP count: each token runs the group ``n_layers / G`` times, so its FLOPs are about that many times
        the cost of one pass through the ``G`` layers.
        """
        total = sum(p.numel() for p in self.parameters())
        idle = 0.0
        for module in self.modules():
            if isinstance(module, SigmaMoE):
                idle += (module.keys.numel() + module.values.numel()) * (1 - module.k / module.n_experts)
            elif isinstance(module, SwitchHeadAttention) and module.n_experts > 1:
                experts = module.value_weight.numel() + module.output_weight.numel()
                idle += experts * (1 - module.k / module.n_experts)
        return int(total - idle)

    @staticmethod
    def initial_loss_scale(cfg) -> float:
        """A fresh model's loss is about ``ln(vocab)`` (one next-token head)."""
        return 1.0
