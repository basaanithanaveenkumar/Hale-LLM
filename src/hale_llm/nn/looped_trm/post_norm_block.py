"""One block of the TRM network: causal attention and a feed-forward network, each followed by a post-norm."""

from __future__ import annotations

import torch
from torch import nn

from hale_llm.nn.attention import MultiHeadAttention
from hale_llm.nn.blocks.ffn_registry import build_ffn
from hale_llm.nn.looped_trm.parameter_free_rms_norm import ParameterFreeRMSNorm
from hale_llm.nn.positional.positional_encoding import PositionalEncoding


class PostNormBlock(nn.Module):
    """``h = norm(h + attn(h)); h = norm(h + ffn(h))`` (official ``TinyRecursiveReasoningModel_ACTV1Block``).

    Differences from the official block, all chosen to reuse the shared layers so ``ffn_type: mlp | moe`` work:

    * attention is CAUSAL (the code uses ``causal=False`` for puzzles); needed for next-token prediction.
    * the attention and the dense FFN are the repository's :class:`MultiHeadAttention` / ``build_ffn`` layers, which
      carry biases (the code has none); the biases start at zero (not in the paper/code; chosen to reuse shared layers).
    * the FFN width is ``model.d_ff`` (the code derives it as ``round(4 * d * 2 / 3)`` rounded up to 256).
    """

    def __init__(self, model_cfg, positional: PositionalEncoding | None) -> None:
        super().__init__()
        self.attn = MultiHeadAttention(model_cfg.d_model, model_cfg.n_heads, model_cfg.dropout, True, positional)
        self.attn_norm = ParameterFreeRMSNorm(model_cfg.trm_norm_eps)
        self.ffn = build_ffn(model_cfg.ffn_type, model_cfg)  # dense MLP or DeepseekMoE (the trainer logs .ffn)
        self.ffn_norm = ParameterFreeRMSNorm(model_cfg.trm_norm_eps)

    def forward(
        self,
        hidden: torch.Tensor,
        positions: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
        document_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``[B, S, D]`` in and out."""
        # 1. Causal self-attention, residual, then the post-norm.
        attn_out = self.attn(hidden, positions, key_padding_mask, document_mask)  # [B, S, D]
        hidden = self.attn_norm(hidden + attn_out)  # [B, S, D]
        # 2. Feed-forward, residual, then the post-norm.
        ffn_out = self.ffn(hidden)  # [B, S, D]
        return self.ffn_norm(hidden + ffn_out)  # [B, S, D]
