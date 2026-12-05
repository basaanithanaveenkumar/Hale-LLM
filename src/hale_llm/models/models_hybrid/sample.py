"""Generation for the hybrid model: the plain token-by-token sampler."""

from hale_llm.models.models_autoregressive.sample import sample_autoregressive
from hale_llm.models.models_hybrid.variants import HYBRID_VARIANT
from hale_llm.registry import register_sampler

register_sampler(HYBRID_VARIANT)(sample_autoregressive)
