"""Huginn's weight initialisation: the "small init" of Takase et al. (2024), from truncated normals."""

from __future__ import annotations

import math
from collections.abc import Iterable

from torch import nn

from hale_llm.nn.blocks.feed_forward import FeedForward
from hale_llm.nn.looped_huginn.sandwich_block import SandwichBlock


def takase_std(d_model: int) -> float:
    """``sigma_h = sqrt(2 / (5 h))``: the std of every weight except the out-projections."""
    return math.sqrt(2.0 / (5.0 * d_model))


def truncated_normal_(tensor, std: float) -> None:
    """``N(0, std^2)`` truncated at ``+-3 std`` (``wrapped_trunc_normal`` in ``recpre/init.py``)."""
    nn.init.trunc_normal_(tensor, mean=0.0, std=std, a=-3.0 * std, b=3.0 * std)


def init_takase(root: nn.Module, blocks: Iterable[SandwichBlock], d_model: int, effective_depth: int) -> None:
    """Initialise ``root`` as the released Huginn model (``init_strategy: takase`` in its config).

    Paper Sec. 4.1 / ``recpre/init.py`` table ``"takase"``:

    * every Linear and Embedding weight (q, k, v, both halves of the gated MLP's input matrix, the adapter, the head,
      the embedding): truncated normal with ``sigma_h^2 = 2 / (5 h)``;
    * the out-projections (attention output, MLP output): ``sigma_out = sigma_h / sqrt(2 l)``, i.e. ``sigma_out^2 =
      1 / (5 h l)``, where ``l = l_P + r_bar l_R + l_C`` is the effective depth (132 for the released model);
    * norm gains 1, biases 0 (the q / k biases start at zero).

    Not in the paper / code, chosen here: a mixture of experts is treated like the dense MLP (every expert's ``w2`` is
    an out-projection, the router a plain weight), and a learned position table (only with ``pos_encoding: learned``;
    Huginn uses RoPE) keeps its own initialisation.
    """
    std = takase_std(d_model)
    out_std = std / math.sqrt(2.0 * effective_depth)
    # 1. Every weight matrix and embedding: sigma_h; biases zero.
    for module in root.modules():
        if isinstance(module, (nn.Linear, nn.Embedding)):
            truncated_normal_(module.weight, std)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)
    # 2. The layers that write into the residual stream: sigma_out.
    for block in blocks:
        truncated_normal_(block.attn.proj.weight, out_std)
        if isinstance(block.ffn, FeedForward):
            truncated_normal_(block.ffn.down.weight, out_std)
        else:  # mixture of experts: every expert's output matrix
            for expert in [*block.ffn.shared_experts, *block.ffn.routed_experts]:
                truncated_normal_(expert.w2.weight, out_std)
