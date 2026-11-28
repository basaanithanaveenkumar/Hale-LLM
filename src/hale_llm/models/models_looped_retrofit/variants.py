"""Names of the model variant this package registers, and of the variants whose checkpoints it reuses."""

from hale_llm.models.models_autoregressive.variants import ALL_VARIANTS as PLAIN_VARIANTS

RETROFIT_VARIANT = "autoregressive_moe_retrofit"
ALL_VARIANTS = (RETROFIT_VARIANT,)
#: A retrofit loads the weights of a trained plain model: the dense or the mixture-of-experts one.
BASE_VARIANTS = PLAIN_VARIANTS
