"""The Tiny Recursive Model as a registered autoregressive variant."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.func import functional_call

from hale_llm.dataloader.collate import register_collate
from hale_llm.models.models_autoregressive.model import collate_autoregressive
from hale_llm.models.models_looped_trm.variants import ALL_VARIANTS, TRM_VARIANT
from hale_llm.nn.looped_trm import TRMBackbone, WeightEMA
from hale_llm.registry import register_variant

for _name in ALL_VARIANTS:
    register_collate(_name)(collate_autoregressive)


@register_variant(TRM_VARIANT)
class TinyRecursiveLM(nn.Module):
    """:class:`TRMBackbone` plus the optional weight EMA.

    ``forward(batch)`` returns next-token logits ``[B, S, V]`` after the full number of supervision steps, so
    evaluation, metrics and the plain autoregressive sampler work unchanged. Training does NOT go through ``forward``:
    the loss (``models_looped_trm/loss.py``) runs the deep-supervision loop on :attr:`backbone` itself.

    With ``model.trm_ema`` the model keeps an EMA of the backbone's weights (updated after every optimizer step through
    PyTorch's global optimizer hook, see :meth:`WeightEMA.attach`) and evaluates / generates with it, as the official ``pretrain.py`` evaluates and checkpoints ``ema_helper.ema_copy``.
    """

    def __init__(self, vocab_size: int, cfg) -> None:
        super().__init__()
        self.backbone = TRMBackbone(vocab_size, cfg.model)
        self.vocab_size = vocab_size
        self.cfg = cfg
        self.uses_moe = cfg.model.ffn_type == "moe"
        self.ema = None
        if cfg.model.trm_ema:
            self.ema = WeightEMA(self.backbone, cfg.model.trm_ema_rate)
            self.ema.attach(self.backbone)  # folded in after every optimizer step, no trainer hook needed
        self.loss_parts: dict[str, torch.Tensor] = {}  # filled by the loss; the lean trainer logs it

    def forward(self, batch: dict) -> torch.Tensor:
        """Logits ``[B, S, V]``; ``batch["supervision_steps"]`` optionally overrides the number of steps."""
        args = (batch["input_ids"],)
        kwargs = {
            "attention_mask": batch.get("attention_mask"),
            "document_ids": batch.get("document_ids"),  # present only when model.document_masking is on
            "supervision_steps": batch.get("supervision_steps"),
        }
        if self.ema is not None and not self.training:
            # Evaluate with the averaged weights; buffers (y_init, z_init, RoPE tables) are the module's own.
            return functional_call(self.backbone, self.ema.shadow_parameters(), args, kwargs)
        return self.backbone(*args, **kwargs)

    @staticmethod
    def initial_loss_scale(cfg) -> float:
        """A fresh model's loss is about ``ln(vocab)`` (the halting term starts near 0.5 * BCE(-5, 0) ~ 0.003)."""
        return 1.0
