"""Looped transformer with additive input injection, h_{t+1} = R(h_t + e) (the Parcae "addition" baseline)."""

from hale_llm.nn.looped_additive.additive_injection import AdditiveInjection
from hale_llm.nn.looped_additive.additive_looped_backbone import AdditiveLoopedBackbone

__all__ = ["AdditiveInjection", "AdditiveLoopedBackbone"]
