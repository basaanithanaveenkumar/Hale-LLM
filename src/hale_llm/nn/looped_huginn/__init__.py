"""Huginn recurrent-depth transformer: sandwich blocks, log-normal Poisson depth sampling, Takase init, the backbone."""

from hale_llm.nn.looped_huginn.build_sandwich_blocks import build_sandwich_blocks
from hale_llm.nn.looped_huginn.depth_sampler import LogNormalPoissonDepthSampler
from hale_llm.nn.looped_huginn.huginn_backbone import HuginnBackbone
from hale_llm.nn.looped_huginn.sandwich_block import SandwichBlock
from hale_llm.nn.looped_huginn.takase_init import init_takase, takase_std

__all__ = [
    "HuginnBackbone",
    "LogNormalPoissonDepthSampler",
    "SandwichBlock",
    "build_sandwich_blocks",
    "init_takase",
    "takase_std",
]
