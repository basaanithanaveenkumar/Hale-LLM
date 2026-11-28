"""Attention Injection (Fully Looped Transformer, arXiv 2605.18797, Sec. 4.2, Eq. 3).

From the second loop on, a block's attention becomes a cross-attention that REUSES the block's own self-attention
weights: the query comes from the previous loop's output ``h_L^(t-1)``, the keys and values from the block's current
input ``z_l^(t)``::

    a_l^(t) = Attention(Q = W_Q h_L^(t-1),  K = W_K z_l^(t),  V = W_V z_l^(t))

No parameter, gate or norm is added. The official code (``nanochat/gpt.py``, ``Block.forward``) does exactly this:
``x + attn(norm(h), norm(x), norm(x))``, with the same causal mask as self-attention. The query at position ``t`` comes
from ``h_L^(t-1)`` at position ``t``, which itself only saw tokens ``0..t``, so the causal mask keeps the model causal.

The functions below run an existing :class:`MultiHeadAttention` with separate query and key/value inputs. They mirror
:class:`HeadAttention` step by step (projections, RoPE, scale, masks, dropout) so that with ``query_inputs is
kv_inputs`` the result equals the ordinary self-attention (a unit test checks it).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from hale_llm.nn.attention.head_attention import HeadAttention
from hale_llm.nn.attention.multi_head_attention import MultiHeadAttention


def attention_injection(
    attention: MultiHeadAttention,
    query_inputs: torch.Tensor,
    kv_inputs: torch.Tensor,
    positions: torch.Tensor,
    key_padding_mask: torch.Tensor | None = None,
    document_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Cross-attention with ``attention``'s weights: queries from ``query_inputs``, keys/values from ``kv_inputs``.

    Both inputs are ``[B, S, D]`` (already normalised by the caller); returns ``[B, S, D]``.
    """
    # 1. Every head attends on its own, with the query taken from the other input.
    head_outputs = [
        _injected_head(head, query_inputs, kv_inputs, positions, key_padding_mask, document_mask)
        for head in attention.heads
    ]  # n x [B, S, H]

    # 2. Concatenate the heads back to the model width.
    concat_output = torch.cat(head_outputs, dim=-1)  # [B, S, D]

    # 3. The block's own output projection and dropout.
    output = attention.proj(concat_output)  # [B, S, D]
    return attention.dropout(output)  # [B, S, D]


def _injected_head(
    head: HeadAttention,
    query_inputs: torch.Tensor,
    kv_inputs: torch.Tensor,
    positions: torch.Tensor,
    key_padding_mask: torch.Tensor | None,
    document_mask: torch.Tensor | None,
) -> torch.Tensor:
    """One head of :func:`attention_injection`; ``[B, S, D]`` inputs, ``[B, S, H]`` output."""
    S = kv_inputs.size(1)
    dropout_p = head.dropout_p if head.training else 0.0

    # 1. The head's own projections: Q from the previous loop's output, K and V from the current input.
    query = head.query_proj(query_inputs)  # [B, S, H]
    key = head.key_proj(kv_inputs)  # [B, S, H]
    value = head.value_proj(kv_inputs)  # [B, S, H]

    # 2. RoPE on queries and keys at the same positions (the official code rotates both, as in self-attention).
    if head.positional is not None:
        query, key = head.positional.encode_queries_keys(query.unsqueeze(1), key.unsqueeze(1), positions)  # [B, 1, S, H]
        query, key = query.squeeze(1), key.squeeze(1)  # [B, S, H]

    # 3. Fast path when only the causal mask applies.
    if key_padding_mask is None and document_mask is None:
        return F.scaled_dot_product_attention(
            query, key, value, dropout_p=dropout_p, is_causal=head.causal, scale=head.scale
        )  # [B, S, H]

    # 4. Explicit path, as HeadAttention: score, block future / padding / other documents, softmax, mix values.
    scores = torch.matmul(query, key.transpose(-2, -1)) * head.scale  # [B, S, S]
    blocked = torch.zeros(1, S, S, dtype=torch.bool, device=kv_inputs.device)  # [1, S, S]
    if head.causal:
        blocked = blocked | torch.ones(S, S, dtype=torch.bool, device=kv_inputs.device).triu(1)  # [1, S, S]
    if key_padding_mask is not None:
        blocked = blocked | key_padding_mask[:, None, :]  # [B, S, S]
    if document_mask is not None:
        blocked = blocked | document_mask  # [B, S, S]
    # A large finite negative number (not -inf) keeps all-padding rows from turning into NaN.
    scores = scores.masked_fill(blocked, torch.finfo(scores.dtype).min)  # [B, S, S]
    attn_weights = F.dropout(F.softmax(scores, dim=-1), p=dropout_p, training=head.training)  # [B, S, S]
    return torch.matmul(attn_weights, value)  # [B, S, H]
