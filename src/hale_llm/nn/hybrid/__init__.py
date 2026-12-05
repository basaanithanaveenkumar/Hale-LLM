"""Parallel layers: an MoE block and a looped block side by side, fused into one residual stream."""

from hale_llm.nn.hybrid.branch_fusion import BranchFusion
from hale_llm.nn.hybrid.concat_fusion import ConcatFusion
from hale_llm.nn.hybrid.fusion_registry import FUSIONS, build_fusion, register_fusion
from hale_llm.nn.hybrid.gated_fusion import GatedFusion
from hale_llm.nn.hybrid.hybrid_backbone import HybridBackbone
from hale_llm.nn.hybrid.layer_plan import LayerPlan
from hale_llm.nn.hybrid.looped_branch import LoopedBranch
from hale_llm.nn.hybrid.parallel_layer import ParallelLayer
from hale_llm.nn.hybrid.sum_fusion import SumFusion

__all__ = [
    "FUSIONS", "BranchFusion", "ConcatFusion", "GatedFusion", "HybridBackbone", "LayerPlan", "LoopedBranch",
    "ParallelLayer", "SumFusion", "build_fusion", "register_fusion",
]
