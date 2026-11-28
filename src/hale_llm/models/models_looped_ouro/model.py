"""Ouro: the whole transformer stack looped T_max times, with a learned exit gate (arXiv 2510.25741).

Reimplemented from the paper and from the official HF ``ByteDance/Ouro-1.4B`` ``modeling_ouro.py`` (Apache-2.0); no
code was copied from it.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from loguru import logger

from hale_llm.dataloader.collate import register_collate
from hale_llm.models.models_autoregressive.model import collate_autoregressive
from hale_llm.models.models_looped_ouro.variants import ALL_VARIANTS, OURO_VARIANT
from hale_llm.nn.looped_ouro import OuroBackbone
from hale_llm.registry import register_variant

for _name in ALL_VARIANTS:
    register_collate(_name)(collate_autoregressive)


@register_variant(OURO_VARIANT)
class OuroLM(nn.Module):
    """``(sandwich blocks + norm) x T_max``, one exit gate and one LM head shared by every step (see :class:`OuroBackbone`).

    ``forward(batch)`` returns next-token logits ``[B, S, V]`` chosen by the inference exit rule (Q-exit or a fixed
    step; ``batch["exit_step"]`` / ``batch["exit_threshold"]`` override the config), so evaluation, metrics and the shared
    tools work as for every other variant. The training objective needs every step and lives in ``loss.py``.

    ``model.ouro_stage = 2`` (paper Sec. 3.4) freezes the LM: every parameter except the exit gate gets
    ``requires_grad = False`` (the optimizer then skips them), after the weights of a Stage I run are loaded from
    ``ouro_stage2_init_checkpoint``. Loading from a checkpoint here is not in the paper; it is chosen because the trainer
    of this repo has no "initialise from" option and Stage II is meaningless on a random LM.
    """

    def __init__(self, vocab_size: int, cfg) -> None:
        super().__init__()
        self.backbone = OuroBackbone(vocab_size, cfg.model)
        self.vocab_size = vocab_size
        self.cfg = cfg
        self.uses_moe = cfg.model.ffn_type == "moe"
        if cfg.model.ouro_stage == 2:
            self._prepare_stage_two(cfg.model.ouro_stage2_init_checkpoint)

    def _prepare_stage_two(self, checkpoint: str | None) -> None:
        """Load the Stage I weights (when given) and freeze everything but the exit gate."""
        if checkpoint is not None:
            path = Path(checkpoint)
            if not path.is_file():
                raise FileNotFoundError(f"ouro_stage2_init_checkpoint={checkpoint} does not exist")
            # The trainer's last.pt holds tensors, numbers, strings and cfg.model_dump() (plain dicts): a safe
            # tensors-only load is enough (tested against a real trainer checkpoint).
            state = torch.load(path, map_location="cpu", weights_only=True)
            self.load_state_dict(state.get("model_state_dict", state))
            logger.info("Ouro Stage II: loaded the Stage I weights from {}", path)
        else:
            logger.warning("Ouro Stage II without ouro_stage2_init_checkpoint: the gate is trained on an untrained LM")
        for name, parameter in self.named_parameters():
            parameter.requires_grad_(name.startswith("backbone.gate."))

    def forward(self, batch: dict) -> torch.Tensor:
        return self.backbone(
            batch["input_ids"],
            attention_mask=batch.get("attention_mask"),
            document_ids=batch.get("document_ids"),  # present only when model.document_masking is on
            exit_step=batch.get("exit_step"),
            exit_threshold=batch.get("exit_threshold"),
            exit_mode="fixed" if batch.get("exit_step") is not None else None,
        )

    def next_token_logits(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Last-position logits ``[B, V]`` and the step each row exited at ``[B]`` (generation with real early exit)."""
        return self.backbone.next_token_logits(batch["input_ids"], attention_mask=batch.get("attention_mask"))

    @staticmethod
    def initial_loss_scale(cfg) -> float:
        """A fresh model's loss is about ``ln(vocab)``: ``sum_t p(t) L_t`` with every ``L_t ~ ln(vocab)``.

        The ``- beta H(p)`` term lowers it by at most ``beta ln(T_max)`` (0.14 for the defaults), which the dry run's
        tolerance absorbs.
        """
        return 1.0
