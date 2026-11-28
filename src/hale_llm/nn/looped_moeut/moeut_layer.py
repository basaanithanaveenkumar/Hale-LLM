"""One MoEUT layer with peri-layernorm (paper Sec. 2.4; official ``MoEUTLayer``)."""

from __future__ import annotations

import torch
from torch import nn

from hale_llm.nn.looped_moeut.switch_head_attention import SwitchHeadAttention
from hale_llm.nn.norm import build_norm


class MoEUTLayer(nn.Module):
    """SwitchHead attention, then a feed-forward, each added to the residual; norms only where a sigmoid follows.

    Peri-layernorm, exactly as the official ``MoEUTLayer.forward``::

        x_n  = LN1(x)
        x    = x + Dropout(Attention(q, k and selections from x_n, values from x))
        x    = x + FFN(experts read x, expert selection from LN2(x))

    The residual stream itself is never normalised, and neither is the input of the values or of the experts: only
    the linear maps followed by a sigmoid or softmax (Q, K, the expert selections; the final head in the backbone) see
    a normed input. With a dense feed-forward (``ffn_type: mlp``) there is no selection, so there is no ``LN2``.

    ``forward`` returns the new residual and the raw selection logits of this call, keyed by stream
    (``"ffn"``, ``"attention_output"``, ``"attention_value"``), for the balancing loss.
    """

    def __init__(self, attention: SwitchHeadAttention, ffn: nn.Module, d_model: int, norm_type: str = "layer",
                 dropout: float = 0.0) -> None:
        super().__init__()
        self.attention = attention
        self.attention_norm = build_norm(norm_type, d_model)  # LN1: input of Q, K and the attention selections
        self.ffn = ffn
        # LN2: input of the feed-forward's expert selection only (none for a dense feed-forward).
        self.selection_norm = build_norm(norm_type, d_model) if ffn.needs_selection_input else None
        self.dropout = nn.Dropout(dropout)  # the official code drops out only the attention output

    @torch.no_grad()
    def reset_parameters(self, std_scale: float) -> None:
        """Initialise attention and feed-forward. The norms keep their construction values (weight 1, bias 0), which
        is what the official ``reset_parameters`` sets them to."""
        self.attention.reset_parameters(std_scale)
        self.ffn.reset_parameters(std_scale)

    def forward(
        self,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """``[B, S, d]`` -> ``([B, S, d], {stream: logits})``."""
        # 1. Attention: Q, K and the selections read the normed input, the values read the raw residual.
        normed = self.attention_norm(hidden)  # [B, S, d]
        attended, attention_logits = self.attention(normed, hidden, positions, attn_mask)  # [B, S, d], 2 x [B,S,H,E]
        hidden = hidden + self.dropout(attended)  # [B, S, d]

        # 2. Feed-forward: the experts read the raw residual, only the selection reads LN2 of it.
        selection_input = self.selection_norm(hidden) if self.selection_norm is not None else None  # [B, S, d]
        update, ffn_logits = self.ffn(hidden, selection_input)  # [B, S, d], [B, S, E] or None
        hidden = hidden + update  # [B, S, d]

        # 3. The raw selection logits of this call, for the balancing loss.
        logits: dict[str, torch.Tensor] = {}
        if ffn_logits is not None:
            logits["ffn"] = ffn_logits
        if attention_logits:
            logits["attention_output"], logits["attention_value"] = attention_logits
        return hidden, logits
