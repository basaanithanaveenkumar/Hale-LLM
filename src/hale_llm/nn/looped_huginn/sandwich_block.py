"""The "sandwich" transformer layer of Huginn: a norm before AND after attention and the feed-forward network."""

from __future__ import annotations

import torch
from torch import nn

from hale_llm.nn.attention import MultiHeadAttention
from hale_llm.nn.blocks.feed_forward import FeedForward
from hale_llm.nn.norm import build_norm
from hale_llm.nn.positional.positional_encoding import PositionalEncoding


class SandwichBlock(nn.Module):
    """One Huginn layer (Geiping et al. 2025, Sec. 3.2; ``SandwichBlock`` in ``recpre/model_dynamic.py``)::

        x_hat = n_2( x + Attn( n_1(x) ) )
        x_out = n_4( x_hat + MLP( n_3(x_hat) ) )

    Unlike a pre-norm block, the residual SUM is normalised (``n_2``, ``n_4``), so every layer hands on a vector of unit
    RMS. That keeps the state bounded however often the recurrent layers are looped; the paper finds this is what lets
    the recurrence train at scale.

    The paper's block has "learnable biases on queries and keys, and nowhere else". The shared attention and feed-forward
    modules are reused here, so this block (a) adds a zero-initialised bias to every head's query and key projection
    when ``qk_bias`` (Huginn's ``qk_bias`` is added before RoPE, as a Linear bias is), and (b) removes the biases of the
    attention output projection and of the dense feed-forward layers. Mixture-of-experts layers are used as built: their
    experts have no biases; the router is not part of the paper.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ffn: nn.Module,
        dropout: float = 0.0,
        norm_type: str = "rms",
        positional: PositionalEncoding | None = None,
        qk_bias: bool = True,
    ) -> None:
        super().__init__()
        # 1. Causal attention and the feed-forward network, built by the shared modules.
        self.attn = MultiHeadAttention(d_model, n_heads, dropout, causal=True, positional=positional)
        self.ffn = ffn
        # 2. The four norms of the sandwich (n_1 before attention, n_2 after it, n_3 / n_4 around the feed-forward).
        self.norm_1 = build_norm(norm_type, d_model)
        self.norm_2 = build_norm(norm_type, d_model)
        self.norm_3 = build_norm(norm_type, d_model)
        self.norm_4 = build_norm(norm_type, d_model)
        # 3. Biases: on queries and keys only.
        self._set_biases(qk_bias)

    def _set_biases(self, qk_bias: bool) -> None:
        """Give queries and keys a bias (if asked) and drop every other bias of the dense layers."""
        for head in self.attn.heads:
            for projection in (head.query_proj, head.key_proj):
                if qk_bias:
                    projection.bias = nn.Parameter(torch.zeros(projection.out_features))
        self.attn.proj.register_parameter("bias", None)
        if isinstance(self.ffn, FeedForward):
            for linear in (self.ffn.up, self.ffn.down, self.ffn.gate):
                if linear is not None:
                    linear.register_parameter("bias", None)

    def forward(
        self,
        inputs: torch.Tensor,
        positions: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
        document_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``[B, S, D]`` in and out; the output has unit RMS per token (times the gain of ``norm_4``)."""
        # 1. Attention on the normalised input, residual, then normalise the sum.
        attn_output = self.attn(self.norm_1(inputs), positions, key_padding_mask, document_mask)  # [B, S, D]
        x = self.norm_2(inputs + attn_output)  # [B, S, D]

        # 2. Feed-forward on the normalised stream, residual, then normalise the sum.
        ffn_output = self.ffn(self.norm_3(x))  # [B, S, D]
        return self.norm_4(x + ffn_output)  # [B, S, D]
