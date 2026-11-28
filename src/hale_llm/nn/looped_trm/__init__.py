"""Tiny Recursive Model (Jolicoeur-Martineau 2025): one tiny network, latent recursion, deep supervision and ACT halting."""

from hale_llm.nn.looped_trm.halting_head import HaltingHead
from hale_llm.nn.looped_trm.halting_policy import HaltingPolicy
from hale_llm.nn.looped_trm.parameter_free_rms_norm import ParameterFreeRMSNorm
from hale_llm.nn.looped_trm.post_norm_block import PostNormBlock
from hale_llm.nn.looped_trm.tiny_recursive_network import TinyRecursiveNetwork
from hale_llm.nn.looped_trm.trm_backbone import TRMBackbone
from hale_llm.nn.looped_trm.weight_ema import WeightEMA

__all__ = [
    "HaltingHead",
    "HaltingPolicy",
    "ParameterFreeRMSNorm",
    "PostNormBlock",
    "TRMBackbone",
    "TinyRecursiveNetwork",
    "WeightEMA",
]
