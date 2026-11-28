"""Relaxed Recursive Transformers (Bae et al., arXiv 2410.20672): shared looped blocks with layer-wise LoRA."""

from hale_llm.nn.looped_relaxed.block_lora import BlockLoRA
from hale_llm.nn.looped_relaxed.lora_delta import LoRADelta
from hale_llm.nn.looped_relaxed.relaxed_backbone import RelaxedRecursiveBackbone
from hale_llm.nn.looped_relaxed.sharing_schedule import SHARING_STRATEGIES, SharingSchedule
from hale_llm.nn.looped_relaxed.svd_lora_initializer import INIT_STRATEGIES, SvdLoRAInitializer

__all__ = [
    "INIT_STRATEGIES",
    "SHARING_STRATEGIES",
    "BlockLoRA",
    "LoRADelta",
    "RelaxedRecursiveBackbone",
    "SharingSchedule",
    "SvdLoRAInitializer",
]
