"""STARS (arXiv 2605.26733): a Jacobian penalty for any looped model, log-normal depth sampling, and Parcae + STARS."""

from hale_llm.nn.looped_stars.log_normal_depth_sampler import LogNormalDepthSampler
from hale_llm.nn.looped_stars.loop_jacobian_regularizer import LoopJacobianRegularizer
from hale_llm.nn.looped_stars.stars_looped_backbone import StarsLoopedBackbone

__all__ = ["LogNormalDepthSampler", "LoopJacobianRegularizer", "StarsLoopedBackbone"]
