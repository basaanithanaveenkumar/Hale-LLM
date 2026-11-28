"""Build the shared stack of sandwich-norm blocks from a model config."""

from __future__ import annotations

from torch import nn

from hale_llm.nn.blocks.ffn_registry import build_ffn
from hale_llm.nn.looped_ouro.sandwich_block import SandwichTransformerBlock
from hale_llm.nn.positional.positional_encoding import PositionalEncoding


def build_sandwich_blocks(model_cfg, n_layers: int, positional: PositionalEncoding | None) -> nn.ModuleList:
    """``n_layers`` causal :class:`SandwichTransformerBlock` s, configured exactly like :func:`hale_llm.nn.blocks.build_blocks`.

    Width, heads, dropout, norm and feed-forward type (``mlp`` or ``moe``) come from ``model_cfg``; the blocks share
    ``positional`` (RoPE), as in the plain trunk.
    """
    return nn.ModuleList(
        SandwichTransformerBlock(
            model_cfg.d_model,
            model_cfg.n_heads,
            ffn=build_ffn(model_cfg.ffn_type, model_cfg),
            dropout=model_cfg.dropout,
            causal=True,
            norm_type=model_cfg.norm_type,
            positional=positional,
        )
        for _ in range(n_layers)
    )
