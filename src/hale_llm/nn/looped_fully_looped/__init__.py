"""Fully Looped Transformer (arXiv 2605.18797): the whole stack looped, with Attention Injection from loop 2 on."""

from hale_llm.nn.looped_fully_looped.attention_injection import attention_injection
from hale_llm.nn.looped_fully_looped.fully_looped_backbone import (
    SUPERVISED_LOOPS,
    FullyLoopedBackbone,
    supervised_loop_indices,
)
from hale_llm.nn.looped_fully_looped.injected_block import injected_block_forward

__all__ = [
    "SUPERVISED_LOOPS",
    "FullyLoopedBackbone",
    "attention_injection",
    "injected_block_forward",
    "supervised_loop_indices",
]
