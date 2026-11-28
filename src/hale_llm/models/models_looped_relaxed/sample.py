"""Generation for the relaxed recursive model: the plain token-by-token sampler (each step runs all K x B depths)."""

from hale_llm.models.models_autoregressive.sample import sample_autoregressive
from hale_llm.models.models_looped_relaxed.variants import ALL_VARIANTS
from hale_llm.registry import register_sampler

for _name in ALL_VARIANTS:
    register_sampler(_name)(sample_autoregressive)
