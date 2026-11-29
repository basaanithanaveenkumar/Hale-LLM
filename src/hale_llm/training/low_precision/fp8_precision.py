"""FP8 / FP4 training for the lean trainer: bf16 autocast plus Transformer Engine low-precision
linears."""

from __future__ import annotations

import contextlib

import torch
from loguru import logger
from torch import nn

from hale_llm.training.low_precision.low_precision_backend import LowPrecisionBackend
from hale_llm.training.low_precision.low_precision_linear_converter import (
    LowPrecisionLinearConverter,
)
from hale_llm.training.low_precision.low_precision_recipe import LowPrecisionRecipe
from hale_llm.training.low_precision.registry import (
    LOW_PRECISION_RECIPES,
    get_low_precision_recipe,
)
from hale_llm.training.low_precision.repeated_call_guard import RepeatedCallGuard
from hale_llm.training.low_precision.row_padded_linear import RowPaddedLinear
from hale_llm.training.low_precision.transformer_engine_backend import TransformerEngineBackend
from hale_llm.training.mixed_precision import MixedPrecision


class Fp8Precision(MixedPrecision):
    """``train.lean.precision: fp8`` (and ``fp4``), following github.com/alint77/nanogpt-fp8::

        with torch.autocast("cuda", dtype=torch.bfloat16):  # the rest (attention, norms) in bf16
            with te.autocast(enabled=True, recipe=recipe):   # converted linears in FP8
                loss = model(...)
        loss.backward()                                      # outside both contexts

    Master weights, gradients and optimizer state stay fp32; only the GEMM inputs are cast to FP8.
    There is no loss scaling (the bf16 range, plus per-tensor FP8 scales, need none), so the
    inherited ``GradScaler`` is disabled. The linears are converted by :meth:`prepare_model`.

    ``fp4`` is the same machinery with an FP4 recipe (``nvfp4``): only the recipe object and the
    shape rules differ, so both precisions share this class; :attr:`name` is the recipe's family.
    """

    #: The recipe used when ``low_precision.recipe`` is left out (null), per precision.
    DEFAULT_RECIPES = {"fp8": "delayed", "fp4": "nvfp4"}

    def __init__(
        self,
        backend: LowPrecisionBackend,
        recipe: LowPrecisionRecipe,
        settings,
        device_type: str = "cuda",
        amax_reduction_group=None,
    ) -> None:
        """Prefer :meth:`from_config`, which checks the hardware first."""
        super().__init__(device_type, torch.bfloat16)  # bf16 autocast, GradScaler disabled
        self.backend = backend
        self.recipe = recipe
        self.settings = settings
        self.te_recipe = recipe.build(
            backend.recipe_module, settings, compute_capability=backend.compute_capability()
        )
        self.amax_reduction_group = amax_reduction_group
        # DelayedScaling: one call per module per region, enforced (see RepeatedCallGuard).
        self.guard = None if recipe.allows_repeated_calls else RepeatedCallGuard(recipe.name)

    @classmethod
    def from_config(
        cls,
        settings,
        device: str,
        backend: LowPrecisionBackend | None = None,
        precision: str = "fp8",
    ) -> Fp8Precision:
        """Check that ``precision`` (``fp8`` or ``fp4``) can run here with the configured recipe,
        then build it; ``ValueError`` with the reason if not."""
        # Step 1: FP8 / FP4 kernels exist only for NVIDIA GPUs.
        if device != "cuda" or not torch.cuda.is_available():
            need = "8.9 (fp8) / 10.0 (fp4)"
            raise ValueError(
                f"train.lean.precision: {precision} needs a CUDA GPU with compute capability >= "
                f"{need} (device is {device!r}); use bf16 or fp32 on CPU / MPS"
            )
        # Step 2: the recipe (KeyError -> ValueError so every config mistake reads the same way),
        # then whether it is one of this precision's recipes.
        recipe = cls._recipe_for(settings.recipe, precision)
        # Step 3: the library, then whether this TE release and this GPU support the recipe.
        backend = backend or TransformerEngineBackend.load()
        recipe.check_supported(backend.recipe_module, backend.compute_capability())
        # Step 4: data-parallel runs reduce the delayed-scaling amaxes over every rank (the lean
        # trainer is data parallel only, so that is the default group). Single process: None, TE
        # skips the reduction.
        group = None
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            group = torch.distributed.group.WORLD
        logger.info(
            "precision={} recipe={} (bf16 outside the converted linears) exclude={} amax group={}",
            precision,
            recipe.name,
            settings.exclude,
            "world" if group is not None else None,
        )
        return cls(backend, recipe, settings, "cuda", group)

    @classmethod
    def _recipe_for(cls, name: str | None, precision: str) -> LowPrecisionRecipe:
        """The recipe registered as ``name`` (None: the precision's default), of ``precision``'s
        family."""
        if precision not in cls.DEFAULT_RECIPES:
            raise ValueError(f"precision {precision!r} is not a low-precision setting (fp8, fp4)")
        try:
            recipe = get_low_precision_recipe(name or cls.DEFAULT_RECIPES[precision])
        except KeyError as error:
            raise ValueError(f"train.lean.low_precision.recipe: {error.args[0]}") from error
        if recipe.family != precision:
            same_family = sorted(
                key
                for key, recipe_class in LOW_PRECISION_RECIPES.items.items()
                if recipe_class.family == precision
            )
            raise ValueError(
                f"train.lean.low_precision.recipe: {recipe.name!r} is an {recipe.family} recipe, "
                f"but train.lean.precision is {precision}; set precision: {recipe.family} or pick "
                f"one of the {precision} recipes {same_family}"
            )
        return recipe

    @property
    def name(self) -> str:
        """``fp8`` or ``fp4``: the family of the recipe."""
        return self.recipe.family

    def prepare_model(self, model: nn.Module) -> nn.Module:
        """Swap the eligible linears for FP8 ones, in place: after init, before the optimizer."""
        converter = LowPrecisionLinearConverter(
            self.backend.linear_class,
            self.settings.exclude,
            self.recipe.feature_multiple,
            self.recipe.row_multiple,
        )
        report = converter.convert(model)
        if not report.converted:
            logger.warning(
                "precision={} but no linear layer was eligible: the model trains in bf16",
                self.name,
            )
        if self.guard is not None:
            self.guard.attach(report.converted)
        return model

    def autocast(self):
        """bf16 autocast, the repeated-call guard (delayed only), TE's FP8 autocast innermost."""
        stack = contextlib.ExitStack()
        stack.enter_context(torch.autocast(device_type=self.device_type, dtype=self.dtype))
        if self.guard is not None:
            stack.enter_context(self.guard.region())
        stack.enter_context(self.backend.autocast(self.te_recipe, self.amax_reduction_group))
        return stack

    @staticmethod
    def _fp8_state_keys(model: nn.Module) -> set[str]:
        """``<module>._extra_state`` of every converted linear (where TE keeps its FP8 scales)."""
        return {
            f"{name}._extra_state"
            for name, module in model.named_modules(remove_duplicate=False)
            if isinstance(module, RowPaddedLinear)
        }

    def model_state_dict(self, model: nn.Module) -> dict:
        """Weights with TE's FP8 state removed, so the checkpoint loads into a plain (bf16 / CPU /
        Mac) model.

        Only the converted linears' ``_extra_state`` is dropped; other modules' extra state (the MTP
        offset assigner) is kept. The resume checkpoint saves the full ``state_dict()`` instead,
        scales included.
        """
        state = model.state_dict()
        for key in self._fp8_state_keys(model):
            state.pop(key, None)
        return state

    def load_model_state(self, model: nn.Module, state: dict) -> None:
        """Load weights, tolerating a different set of FP8 scaling states; anything else must match
        exactly.

        A converted linear may lack its ``_extra_state`` (the checkpoint was written without TE: TE
        then starts its scaling history afresh), and a linear that is no longer converted
        (``exclude`` changed) may have one it cannot use. Every other missing or unexpected key is
        an error, as with strict loading.
        """
        # Step 1: which extra-state keys may differ: the converted linears' and those of plain
        # linears.
        converted = self._fp8_state_keys(model)
        plain = {
            f"{name}._extra_state"
            for name, module in model.named_modules(remove_duplicate=False)
            if type(module) is nn.Linear
        }
        # Step 2: load leniently, then apply the strict rule to everything else.
        result = model.load_state_dict(state, strict=False)
        missing = [key for key in result.missing_keys if key not in converted]
        unexpected = [key for key in result.unexpected_keys if key not in plain]
        if missing or unexpected:
            raise RuntimeError(
                f"error loading the model state: missing keys {missing}, "
                f"unexpected keys {unexpected}"
            )
        if len(missing) != len(result.missing_keys):
            logger.info(
                "checkpoint has no FP8 scaling state for some linears; "
                "Transformer Engine starts it afresh"
            )
