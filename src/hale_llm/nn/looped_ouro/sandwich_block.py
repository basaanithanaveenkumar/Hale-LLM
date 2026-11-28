"""The sandwich-norm decoder block of Ouro: a norm before AND after each sub-layer."""

from __future__ import annotations

import torch
from torch import nn

from hale_llm.nn.blocks.transformer_block import TransformerBlock
from hale_llm.nn.norm import build_norm
from hale_llm.nn.positional.positional_encoding import PositionalEncoding


class SandwichTransformerBlock(TransformerBlock):
    """``x + norm_post(attn(norm_pre(x)))``, then ``x + norm_post(ffn(norm_pre(x)))``.

    This is ``OuroDecoderLayer.forward`` of the official code (HF ``ByteDance/Ouro-1.4B``, ``modeling_ouro.py``):
    ``input_layernorm`` -> attention -> ``input_layernorm_2`` -> residual add, then ``post_attention_layernorm`` -> MLP ->
    ``post_attention_layernorm_2`` -> residual add. The paper (Sec. 4.1) only mentions the norm *before* each sub-layer;
    the code has both, and the code is followed here. The pre-norms are the parent's ``norm1`` / ``norm2`` (so the
    attention, the feed-forward network and their norms are built exactly like every other block of the repo); the two
    post-norms are new.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ffn: nn.Module,
        dropout: float = 0.0,
        causal: bool = True,
        norm_type: str = "layer",
        positional: PositionalEncoding | None = None,
    ) -> None:
        super().__init__(d_model, n_heads, ffn, dropout, causal, norm_type, positional)
        self.attn_out_norm = build_norm(norm_type, d_model)  # input_layernorm_2 in the official code
        self.ffn_out_norm = build_norm(norm_type, d_model)  # post_attention_layernorm_2 in the official code

    def forward(
        self,
        inputs: torch.Tensor,
        positions: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
        document_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``[B, S, D]`` in and out."""
        # 1. Attention sub-layer: pre-norm, attention, post-norm, residual.
        attn_output = self.attn(self.norm1(inputs), positions, key_padding_mask, document_mask)  # [B, S, D]
        x = inputs + self.attn_out_norm(attn_output)  # [B, S, D]

        # 2. Feed-forward sub-layer: pre-norm, FFN (dense or experts), post-norm, residual.
        ffn_output = self.ffn(self.norm2(x))  # [B, S, D]
        return x + self.ffn_out_norm(ffn_output)  # [B, S, D]
