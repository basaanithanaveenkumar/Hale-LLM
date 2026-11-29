"""One low-precision recipe: how its Transformer Engine recipe object is built, what it needs."""

from __future__ import annotations

from abc import ABC, abstractmethod
from types import ModuleType
from typing import Any


class LowPrecisionRecipe(ABC):
    """Describes one Transformer Engine scaling recipe to the trainer.

    A subclass is registered under a YAML name with :func:`register_low_precision_recipe`
    (``train.lean.low_precision.recipe``). The trainer never names a recipe class itself, so a new
    format (for example NVFP4 on Blackwell) is one new file plus one import in ``__init__.py``.

    Class attributes a subclass sets:

    * ``te_class_name``: the class in ``transformer_engine.common.recipe`` it builds (checked to
      exist, because older TE releases lack the newer recipes).
    * ``family``: the ``train.lean.precision`` value it belongs to (``fp8`` or ``fp4``); the
      trainer refuses a recipe of the other family.
    * ``min_compute_capability``: the oldest GPU that runs it, ``(major, minor)``.
    * ``row_multiple``: the flattened token rows of every GEMM input are zero-padded to a multiple
      of this.
    * ``feature_multiple``: only linears whose in and out features are multiples of this are
      converted.
    * ``allows_repeated_calls``: False when one module must run at most once per autocast region
      (DelayedScaling with ``reduce_amax``); the trainer then installs a guard that raises.
    """

    name: str = ""  # set by the registry decorator
    te_class_name: str = ""
    family: str = "fp8"
    min_compute_capability: tuple[int, int] = (8, 9)
    row_multiple: int = 16
    feature_multiple: int = 16
    allows_repeated_calls: bool = True

    @abstractmethod
    def build(
        self,
        recipe_module: ModuleType,
        settings,
        compute_capability: tuple[int, int] | None = None,
    ) -> Any:
        """Return the TE recipe object.

        ``recipe_module`` is ``transformer_engine.common.recipe`` (or a test fake with the same
        names); ``settings`` is the
        :class:`~hale_llm.config.sections.low_precision.LowPrecisionConfig`;
        ``compute_capability`` is the GPU's ``(major, minor)``, for recipes whose options depend on
        it (NVFP4 on sm 12.x), or None when unknown.
        """

    def check_supported(
        self, recipe_module: ModuleType, compute_capability: tuple[int, int]
    ) -> None:
        """Raise ``ValueError`` if this TE release or this GPU cannot run the recipe."""
        # Step 1: the TE release must ship the recipe class (MXFP8 and NVFP4 are recent additions).
        if not hasattr(recipe_module, self.te_class_name):
            raise ValueError(
                f"low_precision.recipe={self.name!r} needs "
                f"transformer_engine.common.recipe.{self.te_class_name}, "
                "which this Transformer Engine version does not have; upgrade transformer_engine"
            )
        # Step 2: the GPU must be new enough for the number format.
        if tuple(compute_capability) < tuple(self.min_compute_capability):
            need = ".".join(map(str, self.min_compute_capability))
            have = ".".join(map(str, compute_capability))
            raise ValueError(
                f"low_precision.recipe={self.name!r} needs CUDA compute capability >= {need}, "
                f"this GPU has {have}; use train.lean.precision: bf16"
            )
