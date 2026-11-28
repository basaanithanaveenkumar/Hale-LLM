"""Chooses which ``nn.Linear`` layers a low-precision recipe converts, and swaps them in place."""

from __future__ import annotations

from collections.abc import Callable

from loguru import logger
from torch import nn


class LinearSelector:
    """Picks the plain ``nn.Linear`` layers a recipe can convert, as TorchTitan does.

    A linear is converted when

    * it is exactly ``nn.Linear`` (a subclass, such as an already converted layer, is left alone),
    * none of its names contains a ``skip_modules`` substring (``lm_head`` by default: the
      output head stays in high precision, as in TorchTitan's recipes), and
    * both ``in_features`` and ``out_features`` are multiples of ``divisor`` (the kernel's
      block size: 16 for FP8, 32 for MXFP8, 128 for NVFP4); others would fail inside the kernel.

    Layers are tracked by identity, so a linear reached through two paths (blocks reused by a
    looped backbone) is converted once and the same converted module is put on every path.
    """

    def __init__(self, skip_modules: list[str], divisor: int, recipe: str) -> None:
        self.skip_modules = list(skip_modules)
        self.divisor = divisor
        self.recipe = recipe

    def select(self, model: nn.Module) -> dict[int, nn.Linear]:
        """Return the eligible linears keyed by ``id``, and log how many were kept back and why."""
        # Step 1: every name each plain linear is reachable by (shared modules have several).
        names: dict[int, list[str]] = {}
        linears: dict[int, nn.Linear] = {}
        for name, module in model.named_modules(remove_duplicate=False):
            if type(module) is nn.Linear:
                names.setdefault(id(module), []).append(name)
                linears[id(module)] = module
        # Step 2: sort them into converted, skipped by name, and skipped by shape.
        eligible: dict[int, nn.Linear] = {}
        skipped_by_name: list[str] = []
        skipped_by_shape: list[str] = []
        for key, linear in linears.items():
            label = names[key][0]
            if any(skip in name for name in names[key] for skip in self.skip_modules):
                skipped_by_name.append(label)
            elif linear.in_features % self.divisor or linear.out_features % self.divisor:
                skipped_by_shape.append(f"{label}[{linear.in_features}->{linear.out_features}]")
            else:
                eligible[key] = linear
        # Step 3: say what happened; a recipe that converts nothing is almost always a mistake.
        logger.info(
            "{}: converting {} of {} linear layers ({} skipped by skip_modules={}, "
            "{} skipped because in/out features are not multiples of {})",
            self.recipe,
            len(eligible),
            len(linears),
            len(skipped_by_name),
            self.skip_modules,
            len(skipped_by_shape),
            self.divisor,
        )
        logger.debug(
            "{}: skipped by name {}; skipped by shape {}",
            self.recipe,
            skipped_by_name,
            skipped_by_shape,
        )
        if linears and not eligible:
            logger.warning(
                "{}: no linear layer qualifies, so the model trains entirely in high precision; "
                "widen the layers to multiples of {} or pick another recipe",
                self.recipe,
                self.divisor,
            )
        return eligible

    @staticmethod
    def swap(
        model: nn.Module,
        eligible: dict[int, nn.Linear],
        build: Callable[[nn.Linear], nn.Module],
    ) -> nn.Module:
        """Replace each eligible linear by ``build(linear)`` in place, on every path to it.

        ``build`` must reuse the linear's ``weight`` and ``bias`` parameters, so the state-dict
        keys and the high-precision master weights do not change.
        """
        if type(model) is nn.Linear and id(model) in eligible:
            return build(model)  # the root itself has no parent to swap it in
        converted: dict[int, nn.Module] = {}
        # model.modules() visits each parent once; a shared parent's children dict is one object.
        for parent in list(model.modules()):
            # _modules, not named_children(): it hides a child registered twice.
            for attr, child in list(parent._modules.items()):
                if child is None or id(child) not in eligible:
                    continue
                if id(child) not in converted:
                    converted[id(child)] = build(child)  # one converted module per linear
                setattr(parent, attr, converted[id(child)])
        return model
