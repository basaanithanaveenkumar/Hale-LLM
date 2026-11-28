"""Training-free looping retrofit of a trained plain model (Sun et al. 2024, "Transformer Layers as Painters")."""

from __future__ import annotations

import torch
import torch.nn as nn
from loguru import logger

from hale_llm.dataloader.collate import register_collate
from hale_llm.models.models_autoregressive.model import collate_autoregressive
from hale_llm.models.models_looped_retrofit.variants import ALL_VARIANTS, BASE_VARIANTS, RETROFIT_VARIANT
from hale_llm.nn.looped_retrofit import RetrofitLoopedBackbone
from hale_llm.registry import register_variant

for _name in ALL_VARIANTS:
    register_collate(_name)(collate_autoregressive)


@register_variant(RETROFIT_VARIANT)
class RetrofitLoopedLM(nn.Module):
    """A trained ``autoregressive`` / ``autoregressive_moe`` model with a window of its blocks looped at inference.

    The parameters are exactly the plain model's (``backbone.*``), so its checkpoint loads without conversion. Weights
    come from one of two places:

    * ``base_model=``: a trained plain model object (tests, notebooks); its backbone weights are copied in;
    * ``model.retrofit_checkpoint`` (or ``--checkpoint``): :func:`hale_llm.inference.load_session` reads the plain
      checkpoint, rebuilds this model with the checkpoint's architecture and loads the state dict. The hooks it reads
      are the class attributes below.

    Built without either, the weights are random (like any variant before training). The model starts in eval mode and
    cannot be trained: the registered loss refuses a training step and ``hale-llm-train`` refuses the variant.
    """

    #: ``hale-llm-train`` refuses variants that set this.
    training_free = True
    #: ``load_session`` accepts checkpoints saved by these variants.
    base_variants = BASE_VARIANTS
    #: ``load_session`` keeps these model fields from the YAML (a plain checkpoint does not know them).
    inference_fields = ("retrofit_checkpoint", "retrofit_start", "retrofit_end", "retrofit_repeats", "retrofit_mode")

    def __init__(self, vocab_size: int, cfg, base_model: nn.Module | None = None) -> None:
        super().__init__()
        self.backbone = RetrofitLoopedBackbone(vocab_size, cfg.model)
        self.vocab_size = vocab_size
        self.cfg = cfg
        self.uses_moe = cfg.model.ffn_type == "moe"
        if base_model is not None:
            self._copy_weights_from(base_model)
        self.eval()

    def _copy_weights_from(self, base_model: nn.Module) -> None:
        """Load a trained plain model's backbone (strict: the architecture must match ``cfg.model``)."""
        variant = getattr(base_model, "variant_name", None)
        if variant not in BASE_VARIANTS:
            raise TypeError(f"the retrofit loops a plain model {BASE_VARIANTS}; got {type(base_model).__name__} ({variant!r})")
        self.backbone.load_state_dict(base_model.backbone.state_dict())
        logger.info("retrofit: copied the weights of a trained {} model", variant)

    @staticmethod
    def base_checkpoint_path(cfg) -> str | None:
        """The plain checkpoint ``load_session`` reads when no ``--checkpoint`` is given."""
        return cfg.model.retrofit_checkpoint

    def forward(self, batch: dict) -> torch.Tensor:
        return self.backbone(
            batch["input_ids"],
            attention_mask=batch.get("attention_mask"),
            document_ids=batch.get("document_ids"),  # present only when model.document_masking is on
        )

    @staticmethod
    def initial_loss_scale(cfg) -> float:
        """A random model's loss is about ``ln(vocab)`` (one next-token head)."""
        return 1.0
