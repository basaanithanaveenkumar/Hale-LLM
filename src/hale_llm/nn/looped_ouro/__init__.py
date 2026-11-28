"""Ouro looped language model: sandwich-norm blocks looped T_max times, an exit gate, and the exit distribution."""

from hale_llm.nn.looped_ouro.build_sandwich_blocks import build_sandwich_blocks
from hale_llm.nn.looped_ouro.exit_distribution import exit_cdf, exit_log_probs, exit_probs, q_exit_steps
from hale_llm.nn.looped_ouro.exit_gate import ExitGate
from hale_llm.nn.looped_ouro.ouro_backbone import OuroBackbone
from hale_llm.nn.looped_ouro.sandwich_block import SandwichTransformerBlock

__all__ = [
    "ExitGate",
    "OuroBackbone",
    "SandwichTransformerBlock",
    "build_sandwich_blocks",
    "exit_cdf",
    "exit_log_probs",
    "exit_probs",
    "q_exit_steps",
]
