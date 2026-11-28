"""MoEUT (Csordas et al. 2024, arXiv 2405.16039): grouped universal transformer with sigma-MoE and SwitchHead."""

from hale_llm.nn.looped_moeut.conditional_matmul import conditional_matmul
from hale_llm.nn.looped_moeut.dense_feed_forward import DenseFeedForward
from hale_llm.nn.looped_moeut.entropy_balancing import entropy_balancing_loss, log_mean
from hale_llm.nn.looped_moeut.expert_selector import ExpertSelector
from hale_llm.nn.looped_moeut.ffn_registry import MOEUT_FFNS, build_moeut_ffn, register_moeut_ffn
from hale_llm.nn.looped_moeut.moeut_backbone import MoEUTBackbone
from hale_llm.nn.looped_moeut.moeut_layer import MoEUTLayer
from hale_llm.nn.looped_moeut.sigma_moe import SigmaMoE
from hale_llm.nn.looped_moeut.switch_head_attention import SwitchHeadAttention

__all__ = [
    "MOEUT_FFNS",
    "DenseFeedForward",
    "ExpertSelector",
    "MoEUTBackbone",
    "MoEUTLayer",
    "SigmaMoE",
    "SwitchHeadAttention",
    "build_moeut_ffn",
    "conditional_matmul",
    "entropy_balancing_loss",
    "log_mean",
    "register_moeut_ffn",
]
