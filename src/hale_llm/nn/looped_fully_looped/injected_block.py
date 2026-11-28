"""One transformer block run with Attention Injection (the official code's ``Block.forward`` with ``h`` given)."""

from __future__ import annotations

import torch

from hale_llm.nn.blocks.transformer_block import TransformerBlock
from hale_llm.nn.looped_fully_looped.attention_injection import attention_injection


def injected_block_forward(
    block: TransformerBlock,
    inputs: torch.Tensor,
    previous_output: torch.Tensor,
    positions: torch.Tensor,
    key_padding_mask: torch.Tensor | None = None,
    document_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """``x + Attn(Q=norm(h), K=V=norm(x))``, then ``x + FFN(norm(x))``; all tensors ``[B, S, D]``.

    ``inputs`` is the block's residual input ``z_l^(t)``, ``previous_output`` the previous loop's output
    ``h_L^(t-1)``. Both pass through the block's own pre-attention norm (the official code applies its parameter-free
    ``norm`` to both); the feed-forward half is the block's unchanged.
    """
    # 1. Attention Injection: query from the previous loop, keys and values from the current stream, residual added.
    attn_output = attention_injection(
        block.attn, block.norm1(previous_output), block.norm1(inputs), positions, key_padding_mask, document_mask
    )  # [B, S, D]
    x = inputs + attn_output  # [B, S, D]

    # 2. The block's feed-forward (dense MLP or mixture of experts), with its residual.
    ffn_output = block.ffn(block.norm2(x))  # [B, S, D]
    return x + ffn_output  # [B, S, D]
