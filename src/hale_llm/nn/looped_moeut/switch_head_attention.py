"""SwitchHead: attention whose value and output projections are experts chosen per head (MoEUT paper Sec. 2.2).

Follows the official ``SwitchHeadCore`` + ``SwitchHeadRope`` of github.com/robertcsordas/moeut (``moeut/moeut.py``).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from hale_llm.nn.looped_moeut.conditional_matmul import conditional_matmul
from hale_llm.nn.looped_moeut.expert_selector import ExpertSelector
from hale_llm.nn.looped_moeut.initialisation import renorm_rows
from hale_llm.nn.positional.positional_encoding import PositionalEncoding


class SwitchHeadAttention(nn.Module):
    """``H`` heads; every head picks ``k`` of its ``E`` value experts and ``k`` of its ``E`` output experts per token.

    For head ``h`` and token ``t`` (paper Eqs. 5-9; ``x_n`` = layer-normed input, ``x`` = raw residual)::

        q, k  = x_n W_Q^h, x_n W_K^h                    dense, as in plain attention
        s_V   = sigmoid(x_n W_SV^h)   s_O = sigmoid(x_n W_SO^h)        [E] each, chosen independently
        v     = sum_{e in topk(s_V)} s_V[e] * x W_V^{h,e}               the values read the RAW residual
        a     = softmax(q k^T / sqrt(d_head)) v                         causal, RoPE on part of q and k
        out   = sum_h sum_{e in topk(s_O)} s_O[e] * a W_O^{h,e}

    With ``n_experts == 1`` (the official special case, also our dense ``ffn_type: mlp`` model) the value and output
    projections are ordinary dense matrices and ``s_O = sigmoid(x_n W_SO^h)`` is a learned per-head output gate.

    RoPE rotates only the first ``rope_fraction`` of each head's channels (``SwitchHeadRope.rotate_fraction = 0.5``);
    the ``positional`` module passed in must be built for that many channels.

    ``forward`` returns the raw selection logits ``[output, value]`` (each ``[B, S, H, E]``) for the entropy
    balancing loss, or an empty list when there are no experts.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        head_dim: int,
        n_experts: int,
        k: int,
        expert_dropout: float = 0.0,
        n_rotate: int = 0,
        positional: PositionalEncoding | None = None,
    ) -> None:
        super().__init__()
        if n_experts > 1 and not 1 <= k <= n_experts:
            raise ValueError(f"k={k} must be between 1 and n_experts={n_experts}")
        if not 0 <= n_rotate <= head_dim:
            raise ValueError(f"n_rotate={n_rotate} must be between 0 and head_dim={head_dim}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.n_experts = n_experts
        self.k = k
        self.expert_dropout = expert_dropout
        self.n_rotate = n_rotate
        self.positional = positional  # shared with the backbone; RoPE has no parameters

        # 1. Dense query and key projections.
        self.query = nn.Linear(d_model, n_heads * head_dim, bias=False)
        self.key = nn.Linear(d_model, n_heads * head_dim, bias=False)
        # 2. Value and output projections: one matrix per (head, expert), or one dense matrix each.
        if n_experts > 1:
            self.value_weight = nn.Parameter(torch.empty(n_heads * n_experts, d_model, head_dim))  # [H*E, d, d_head]
            self.output_weight = nn.Parameter(torch.empty(n_heads * n_experts, head_dim, d_model))  # [H*E, d_head, d]
            self.value_selector = ExpertSelector(d_model, n_heads * n_experts)  # W_SV: [H*E, d]
        else:
            self.value_weight = nn.Parameter(torch.empty(n_heads * head_dim, d_model))  # [H*d_head, d]
            self.output_weight = nn.Parameter(torch.empty(d_model, n_heads * head_dim))  # [d, H*d_head]
            self.value_selector = None
        self.output_selector = ExpertSelector(d_model, n_heads * n_experts)  # W_SO (or the output gate): [H*E, d]

    @torch.no_grad()
    def reset_parameters(self, std_scale: float) -> None:
        """The official ``SwitchHeadCore.reset_parameters``; ``std_scale = sqrt(2 / n_layers)``."""
        d, inner = self.d_model, self.n_heads * self.head_dim
        if self.value_selector is not None:
            nn.init.normal_(self.value_selector.expert_selection, 0.0, std_scale / math.sqrt(d))
            renorm_rows(self.value_selector.expert_selection)
        nn.init.normal_(self.output_selector.expert_selection, 0.0, std_scale / math.sqrt(d))
        renorm_rows(self.output_selector.expert_selection)
        nn.init.normal_(self.key.weight, 0.0, std_scale / math.sqrt(d))
        nn.init.normal_(self.query.weight, 0.0, std_scale / math.sqrt(d))
        nn.init.normal_(self.value_weight, 0.0, std_scale / math.sqrt(d))
        nn.init.normal_(self.output_weight, 0.0, std_scale / math.sqrt(inner))

    def _select(self, selector: ExpertSelector, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(logits [B,S,H,E], weights [B,S,H,k], expert ids [B,S,H,k])``; ids already offset to ``h * E + e``."""
        B, S, _ = inputs.shape
        # The official get_sel computes the scores in float32.
        logits = selector(inputs).float().view(B, S, self.n_heads, self.n_experts)  # [B, S, H, E]
        scores = torch.sigmoid(logits)  # [B, S, H, E]
        with torch.no_grad():  # the choice is not differentiable; only the scores are
            ranked = scores
            if self.training and self.expert_dropout > 0:
                ranked = scores.masked_fill(torch.rand_like(scores) < self.expert_dropout, float("-inf"))
            experts = ranked.topk(self.k, dim=-1, sorted=False).indices  # [B, S, H, k]
        weights = torch.gather(scores, -1, experts)  # [B, S, H, k]
        head_offset = (torch.arange(self.n_heads, device=inputs.device) * self.n_experts).view(1, 1, -1, 1)  # [1,1,H,1]
        return logits, weights, experts + head_offset

    def _rotate(self, query: torch.Tensor, key: torch.Tensor, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """RoPE on the first ``n_rotate`` channels of ``[B, H, S, d_head]`` queries and keys, the rest untouched."""
        if self.positional is None or self.n_rotate == 0:
            return query, key
        rotated_q, rotated_k = self.positional.encode_queries_keys(
            query[..., : self.n_rotate], key[..., : self.n_rotate], positions
        )  # [B, H, S, n_rotate] each
        query = torch.cat([rotated_q, query[..., self.n_rotate :]], dim=-1)  # [B, H, S, d_head]
        key = torch.cat([rotated_k, key[..., self.n_rotate :]], dim=-1)  # [B, H, S, d_head]
        return query, key

    def forward(
        self,
        normed: torch.Tensor,
        residual: torch.Tensor,
        positions: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """``normed`` (Q, K and the selections) and ``residual`` (the values), both ``[B, S, d]`` -> ``[B, S, d]``.

        ``attn_mask`` is ``None`` for plain causal attention, or a bool ``[B, 1, S, S]``, ``True`` = may attend.
        """
        B, S, _ = normed.shape
        H, dh, E = self.n_heads, self.head_dim, self.n_experts

        # 1. Queries and keys from the normed input, split into heads. (The official code scales q and k by
        #    d_head^-1/4 each and calls attention with scale 1; scaling the scores by d_head^-1/2 is the same product.)
        query = self.query(normed).view(B, S, H, dh).transpose(1, 2)  # [B, H, S, d_head]
        key = self.key(normed).view(B, S, H, dh).transpose(1, 2)  # [B, H, S, d_head]

        # 2. Values from the RAW residual: k value experts per head, weighted by their sigmoid scores.
        selection_logits: list[torch.Tensor] = []
        if E > 1:
            value_logits, value_w, value_ids = self._select(self.value_selector, normed)  # [B,S,H,E] [B,S,H,k] [B,S,H,k]
            output_logits, output_w, output_ids = self._select(self.output_selector, normed)  # same shapes
            selection_logits = [output_logits, value_logits]  # the official order: (o_sel, v_sel)
            token_ids = torch.arange(B * S, device=normed.device).repeat_interleave(H * self.k)  # [N*H*k]
            per_expert = conditional_matmul(
                residual.reshape(B * S, -1), value_ids.reshape(-1), self.value_weight, token_ids
            )  # [N*H*k, d_head]
            per_expert = per_expert.view(B, S, H, self.k, dh)  # [B, S, H, k, d_head]
            value = (value_w.unsqueeze(-1).to(per_expert.dtype) * per_expert).sum(dim=3)  # [B, S, H, d_head]
        else:
            output_gate = torch.sigmoid(self.output_selector(normed))  # [B, S, H]
            value = F.linear(residual, self.value_weight).view(B, S, H, dh)  # [B, S, H, d_head]
        value = value.transpose(1, 2)  # [B, H, S, d_head]

        # 3. RoPE on part of the channels, then causal scaled dot-product attention.
        query, key = self._rotate(query, key, positions)  # [B, H, S, d_head] each
        value = value.to(query.dtype)
        if attn_mask is None:
            attended = F.scaled_dot_product_attention(query, key, value, is_causal=True)  # [B, H, S, d_head]
        else:
            attended = F.scaled_dot_product_attention(query, key, value, attn_mask=attn_mask)  # [B, H, S, d_head]
        attended = attended.transpose(1, 2)  # [B, S, H, d_head]

        # 4. Output: k output experts per head, summed over the experts AND the heads with their sigmoid weights.
        if E > 1:
            head_rows = torch.arange(B * S * H, device=normed.device).repeat_interleave(self.k)  # [N*H*k]
            per_expert = conditional_matmul(
                attended.reshape(B * S * H, dh), output_ids.reshape(-1), self.output_weight, head_rows
            )  # [N*H*k, d]
            per_expert = per_expert.view(B, S, H * self.k, -1)  # [B, S, H*k, d]
            weights = output_w.reshape(B, S, H * self.k, 1).to(per_expert.dtype)  # [B, S, H*k, 1]
            output = (weights * per_expert).sum(dim=2)  # [B, S, d]
        else:
            gated = attended * output_gate.unsqueeze(-1).to(attended.dtype)  # [B, S, H, d_head]
            output = F.linear(gated.reshape(B, S, H * dh), self.output_weight)  # [B, S, d]
        return output, selection_logits
