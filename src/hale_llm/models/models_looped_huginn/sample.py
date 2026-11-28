"""Generation for Huginn: the plain token-by-token sampler, each step running the fixed test-time number of loops.

Not implemented (they need a KV cache, which the shared sampler does not keep): the paper's zero-shot per-token
adaptive exit (stop looping once KL(successive steps) < 5e-4, Sec. 6.1), KV-cache sharing across loops (Sec. 6.2),
continuous chain-of-thought warm starts (Sec. 6.3) and self-speculative decoding (Sec. 6.4).
"""

from hale_llm.models.models_autoregressive.sample import sample_autoregressive
from hale_llm.models.models_looped_huginn.variants import ALL_VARIANTS
from hale_llm.registry import register_sampler

for _name in ALL_VARIANTS:
    register_sampler(_name)(sample_autoregressive)
