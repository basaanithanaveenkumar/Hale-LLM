"""Generation: the plain token-by-token sampler (each step re-runs the whole prefix for ``fully_looped_eval_loops``).

The sampler has no KV cache, so the official code's "cache only the last loop's K/V" detail does not arise here.
"""

from hale_llm.models.models_autoregressive.sample import sample_autoregressive
from hale_llm.models.models_looped_fully_looped.variants import ALL_VARIANTS
from hale_llm.registry import register_sampler

for _name in ALL_VARIANTS:
    register_sampler(_name)(sample_autoregressive)
