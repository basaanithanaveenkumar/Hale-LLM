"""A trained plain transformer whose middle window of blocks is re-run at inference, with no training."""

from __future__ import annotations

import torch
from loguru import logger

from hale_llm.nn.attention import cross_document_mask
from hale_llm.nn.backbones import TransformerBackbone
from hale_llm.nn.looped_retrofit.registry import build_window_runner


class RetrofitLoopedBackbone(TransformerBackbone):
    """:class:`TransformerBackbone` with the same parameters (so a plain checkpoint loads as is) and a looped window::

        tokens -> embedding -> blocks[0:start] -> WINDOW (model.retrofit_mode, K = retrofit_repeats) -> blocks[end:] -> norm -> lm_head

    The window runner comes from a registry (``block``, ``loop_parallel``, ``middle_repeat``, see
    :mod:`hale_llm.nn.looped_retrofit`). With a mixture of experts the window's MoE blocks are re-run as they are: the
    router picks experts afresh on every pass from the state it is given; nothing is shared or cached between passes.
    """

    def __init__(self, vocab_size: int, model_cfg) -> None:
        super().__init__(vocab_size, model_cfg)
        if model_cfg.retrofit_start is None or model_cfg.retrofit_end is None:
            raise ValueError("the retrofit needs model.retrofit_start and model.retrofit_end (the window [start, end))")
        self.runner = build_window_runner(
            model_cfg.retrofit_mode,
            model_cfg.retrofit_start,
            model_cfg.retrofit_end,
            model_cfg.retrofit_repeats,
            model_cfg.n_layers,
        )
        logger.info("RetrofitLoopedBackbone: {} of {} blocks", self.runner.describe(), model_cfg.n_layers)

    def encode(
        self,
        token_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        document_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``token_ids`` ``[B, S]`` -> final hidden states ``[B, S, D]``; the plain encode with the window looped."""
        B, S = token_ids.shape
        if S > self.max_length:
            raise ValueError(f"sequence of {S} tokens exceeds max_length={self.max_length}")

        # 1. Token ids to vectors, plus a position table if the scheme uses one.
        hidden = self.token_emb(token_ids)  # [B, S, D]
        hidden = self.positional.encode_embeddings(hidden)  # [B, S, D]

        # 2. Which keys are padding, the position of every token, and the per-document mask.
        key_padding = (attention_mask == 0) if attention_mask is not None else None  # [B, S]
        positions = torch.arange(S, device=token_ids.device)  # [S]
        document_mask = cross_document_mask(document_ids) if document_ids is not None else None  # [B, S, S]
        mask_args = (positions, key_padding, document_mask)

        # 3. The blocks before the window, once each.
        for block in self.layers[: self.runner.start]:
            hidden = block(hidden, *mask_args)  # [B, S, D]

        # 4. The window, looped by the configured runner.
        hidden = self.runner.run(self.layers, hidden, mask_args)  # [B, S, D]

        # 5. The blocks after the window, once each.
        for block in self.layers[self.runner.end :]:
            hidden = block(hidden, *mask_args)  # [B, S, D]

        # 6. The final norm.
        return self.norm(hidden)  # [B, S, D]
