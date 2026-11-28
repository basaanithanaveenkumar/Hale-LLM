"""Generation for the retrofit: the plain token-by-token sampler (every step runs the looped window)."""

from hale_llm.models.models_autoregressive.sample import sample_autoregressive
from hale_llm.models.models_looped_retrofit.variants import ALL_VARIANTS
from hale_llm.registry import register_sampler

for _name in ALL_VARIANTS:
    register_sampler(_name)(sample_autoregressive)
