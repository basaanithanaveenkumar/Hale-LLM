"""Pick the TorchTitan recipe function that trains a recipe in MXFP8 or NVFP4.

Why a recipe and not ``--override``: in TorchTitan, MXFP8 and NVFP4 are *model config
transforms* (``MXFP8LinearTransform``, ``NVFP4LinearTransform`` and their grouped MoE
variants in ``torchtitan/config/transform/quantization.py``). A recipe applies them with
``apply_transforms(...)`` while it builds the config. ``--override`` only activates
``@override`` factories registered by name, and TorchTitan registers none for
quantization, so the only supported way to switch a run to low precision from the
command line is to choose the recipe function that already applies the transform.
"""

from __future__ import annotations

from types import MappingProxyType

from loguru import logger

from hale_llm.config.sections.titan import TitanConfig

# (recipe module, bf16 recipe function) -> {mode: low-precision recipe function}.
# Every entry is a function in the vendored TorchTitan (ext_pkgs/torchtitan).
RecipeTable = MappingProxyType[tuple[str, str], dict[str, str]]

_RECIPES: RecipeTable = MappingProxyType({
    ("torchtitan_recipes.tests.models.llama3", "llama3_debugmodel"): {
        "mxfp8": "llama3_debugmodel_mxfp8",  # MXFP8 on every Linear (debugmodel_mxfp8 flavor)
        "nvfp4": "llama3_debugmodel_nvfp4",  # NVFP4 on decoder layers, lm_head stays bf16
    },
    ("torchtitan_recipes.tests.models.llama3", "llama3_8b"): {
        "mxfp8": "llama3_8b_mxfp8",
        "nvfp4": "llama3_8b_first_85_pct_layers_nvfp4",  # last 15% of layers + lm_head bf16
    },
    ("torchtitan_recipes.tests.models.deepseek_v3", "deepseek_v3_debugmodel"): {
        "mxfp8": "deepseek_v3_debugmodel_mxfp8",  # dense Linears + MoE grouped experts
        # NVFP4 on the FFN and routed experts, MXFP8 on attention.wq / attention.wo
        "nvfp4": "deepseek_v3_debugmodel_nvfp4_ffn_mxfp8_attn",
    },
    ("torchtitan_recipes.tests.models.deepseek_v3", "deepseek_v3_16b"): {
        "nvfp4": "deepseek_v3_16b_nvfp4_ffn_mxfp8_attn",
    },
    ("torchtitan_recipes.models.deepseek_v3", "deepseek_v3_671b"): {
        "nvfp4": "deepseek_v3_671b_nvfp4_ffn_mxfp8_attn",
    },
    ("torchtitan_recipes.models.deepseek_v3", "deepseek_v3_671b_dist_moe_bf16"): {
        "mxfp8": "deepseek_v3_671b_dist_moe_mxfp8",
    },
})


class TorchTitanLowPrecisionRecipes:
    """Resolves ``train.titan.low_precision`` to the ``--config`` function TorchTitan runs.

    ``config`` may name either the bf16 recipe (it is swapped for its low-precision
    sibling) or the low-precision recipe itself (it is kept, after checking it matches
    the requested mode). Anything else raises ``ValueError`` naming the known options,
    because silently training in bf16 when FP8/FP4 was asked for would be worse.
    """

    def __init__(self, recipes: RecipeTable = _RECIPES) -> None:
        self._recipes = recipes

    def resolve(self, settings: TitanConfig) -> str:
        """Return the recipe function name to pass as ``--config``."""
        mode, module, config = settings.low_precision, settings.module, settings.config
        if mode == "none":
            return config

        # Step 1: the user already named a low-precision recipe of this module.
        named_mode = self._mode_of(module, config)
        if named_mode is not None:
            if named_mode != mode:
                raise ValueError(
                    f"train.titan.config={config!r} is a {named_mode} recipe, "
                    f"but train.titan.low_precision={mode!r}"
                )
            self._log(mode, module, config)
            return config

        # Step 2: swap the bf16 recipe for its low-precision sibling.
        siblings = self._recipes.get((module, config))
        if siblings is None or mode not in siblings:
            raise ValueError(
                f"No TorchTitan {mode} recipe is known for {module}:{config}. "
                f"Known {mode} recipes: {self._known(mode)}. Either pick one of them, or write "
                "a recipe that calls apply_transforms(...) with the transform and set "
                "train.titan.module/config to it (see docs/low_precision_titan.md)."
            )
        resolved = siblings[mode]
        self._log(mode, module, resolved)
        return resolved

    def _mode_of(self, module: str, config: str) -> str | None:
        """The mode of ``module:config`` if it is a known low-precision recipe, else None."""
        for (recipe_module, _), siblings in self._recipes.items():
            if recipe_module != module:
                continue
            for mode, name in siblings.items():
                if name == config:
                    return mode
        return None

    def _known(self, mode: str) -> list[str]:
        """Every ``module:function`` pair that trains in ``mode`` (for error messages)."""
        return sorted(
            f"{module}:{siblings[mode]}"
            for (module, _), siblings in self._recipes.items()
            if mode in siblings
        )

    @staticmethod
    def _log(mode: str, module: str, config: str) -> None:
        logger.info(
            "torchtitan low precision: {} via recipe {}:{} (needs Blackwell SM100+ GPUs)",
            mode, module, config,
        )
        if mode == "nvfp4":
            # TorchTitan's nvfp4/README.md: experimental, TorchAO prototype, no BC guarantees.
            logger.warning(
                "NVFP4 training in TorchTitan is experimental (TorchAO prototype, limited CI); "
                "check the loss against a bf16 or MXFP8 run"
            )
