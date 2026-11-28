"""Build a stack of Huginn sandwich blocks from a model config."""

from __future__ import annotations

from torch import nn

from hale_llm.nn.blocks.ffn_registry import build_ffn
from hale_llm.nn.looped_huginn.sandwich_block import SandwichBlock
from hale_llm.nn.positional.positional_encoding import PositionalEncoding


def build_sandwich_blocks(model_cfg, n_layers: int, positional: PositionalEncoding | None) -> nn.ModuleList:
    """``n_layers`` causal :class:`SandwichBlock` s; the feed-forward comes from ``model.ffn_type`` (``mlp`` or ``moe``)."""
    return nn.ModuleList(
        SandwichBlock(
            model_cfg.d_model,
            model_cfg.n_heads,
            ffn=build_ffn(model_cfg.ffn_type, model_cfg),
            dropout=model_cfg.dropout,
            norm_type=model_cfg.norm_type,
            positional=positional,
            qk_bias=model_cfg.huginn_qk_bias,
        )
        for _ in range(n_layers)
    )
