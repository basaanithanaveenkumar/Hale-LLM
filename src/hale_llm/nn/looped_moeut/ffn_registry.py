"""``model.ffn_type`` -> the feed-forward and the attention of a MoEUT layer.

``moe`` is MoEUT proper: sigma-MoE feed-forward + SwitchHead attention with ``moeut_att_n_experts`` experts.
``mlp`` is the dense grouped universal transformer: a dense feed-forward + SwitchHead with one expert, i.e. plain
RoPE attention with the official learned output gate (not in the paper; see docs/looped_moeut.md).
"""

from __future__ import annotations

from collections.abc import Callable

from torch import nn

from hale_llm.nn.looped_moeut.dense_feed_forward import DenseFeedForward
from hale_llm.nn.looped_moeut.sigma_moe import SigmaMoE
from hale_llm.registry import NamedRegistry

MOEUT_FFNS = NamedRegistry("moeut_ffn")


def register_moeut_ffn(name: str) -> Callable[[Callable[..., nn.Module]], Callable[..., nn.Module]]:
    """Decorator: register ``builder(model_cfg) -> nn.Module`` as the MoEUT feed-forward called ``name``."""

    def decorator(builder):
        MOEUT_FFNS.add(name, builder)
        return builder

    return decorator


@register_moeut_ffn("moe")
def build_sigma_moe(model_cfg) -> nn.Module:
    return SigmaMoE(
        d_model=model_cfg.d_model,
        n_experts=model_cfg.moeut_ff_n_experts,
        expert_size=model_cfg.moeut_ff_expert_size,
        k=model_cfg.moeut_ff_k,
        expert_dropout=model_cfg.moeut_ff_expert_dropout,
    )


@register_moeut_ffn("mlp")
def build_dense_feed_forward(model_cfg) -> nn.Module:
    return DenseFeedForward(model_cfg.d_model, model_cfg.d_ff, model_cfg.dropout, model_cfg.ffn_activation)


def build_moeut_ffn(model_cfg) -> nn.Module:
    """The feed-forward for ``model_cfg.ffn_type``."""
    return MOEUT_FFNS.get(model_cfg.ffn_type)(model_cfg)


def attention_experts(model_cfg) -> int:
    """SwitchHead experts per head: ``moeut_att_n_experts`` for ``moe``, 1 (dense attention) for ``mlp``."""
    return model_cfg.moeut_att_n_experts if model_cfg.ffn_type == "moe" else 1
