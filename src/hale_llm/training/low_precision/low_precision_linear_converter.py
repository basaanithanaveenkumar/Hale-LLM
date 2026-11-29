"""Swap eligible ``nn.Linear`` layers for low-precision ones, in place, keeping parameter names."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from fnmatch import fnmatchcase

import torch
from loguru import logger
from torch import nn

from hale_llm.training.low_precision.linear_conversion_report import LinearConversionReport
from hale_llm.training.low_precision.row_padded_linear import with_row_padding


class LowPrecisionLinearConverter:
    """Replaces every plain ``nn.Linear`` that can run in low precision with ``linear_class``
    (row-padded).

    A linear stays in high precision when

    * its full module name matches one of the ``exclude`` fnmatch patterns (output head, MoE router,
      ...),
    * its in or out features are not a multiple of ``feature_multiple`` (a kernel shape rule), or
    * its weight is shared with another module (a tied output head): replacing it would untie the
      weights.

    Everything that is not an ``nn.Linear`` (embeddings, norms, the looped injection and readout,
    which are plain Parameters) is never touched. Run it after weight initialisation (the new layers
    copy the weights) and before the optimizer is built (the optimizer must hold the new
    Parameters).
    """

    def __init__(
        self,
        linear_class: type[nn.Module],
        exclude: Sequence[str] = (),
        feature_multiple: int = 16,
        row_multiple: int = 16,
    ) -> None:
        self.linear_class = with_row_padding(linear_class)
        self.exclude = tuple(exclude)
        self.feature_multiple = feature_multiple
        self.row_multiple = row_multiple

    def convert(self, model: nn.Module) -> LinearConversionReport:
        """Convert ``model`` in place and report what was converted and what was skipped."""
        report = LinearConversionReport()
        # Step 1: every place a plain nn.Linear is attached, so a module reachable under two names
        # is replaced everywhere by the same new module (sharing is kept).
        references: dict[int, list[tuple[str, nn.Module, str]]] = defaultdict(list)
        linears: dict[int, nn.Linear] = {}
        for parent_name, parent in model.named_modules(remove_duplicate=False):
            for attr, child in parent.named_children():
                # Exactly nn.Linear: a subclass may have its own forward.
                if type(child) is nn.Linear:
                    name = f"{parent_name}.{attr}" if parent_name else attr
                    references[id(child)].append((name, parent, attr))
                    linears[id(child)] = child
        # Step 2: how many modules own each Parameter; more than one means tied weights.
        owners = Counter(
            id(p) for module in model.modules() for p in module.parameters(recurse=False)
        )

        # Step 3: decide for each linear, then swap it.
        for key, linear in linears.items():
            names = [name for name, _, _ in references[key]]
            reason = self._skip_reason(names, linear, owners)
            if reason is not None:
                report.skipped[names[0]] = reason
                continue
            replacement = self._replacement(linear)
            for _, parent, attr in references[key]:
                setattr(parent, attr, replacement)
            report.converted[names[0]] = replacement

        self._log(report)
        return report

    def _skip_reason(self, names: list[str], linear: nn.Linear, owners: Counter) -> str | None:
        """Why ``linear`` must stay high precision, or None if it can be converted."""
        for pattern in self.exclude:
            if any(fnmatchcase(name, pattern) for name in names):
                return f"excluded by {pattern!r}"
        if (
            linear.in_features % self.feature_multiple
            or linear.out_features % self.feature_multiple
        ):
            shape = f"{linear.in_features}x{linear.out_features}"
            return f"shape {shape} not a multiple of {self.feature_multiple}"
        params = [linear.weight] + ([linear.bias] if linear.bias is not None else [])
        if any(owners[id(p)] > 1 for p in params):
            return "weight shared with another module (tied)"
        return None

    def _replacement(self, linear: nn.Linear) -> nn.Module:
        """A low-precision linear with the same shape, dtype, device, weights, flags and mode."""
        weight = linear.weight
        # te.Linear initialises its own weights (random draws) before they are overwritten below;
        # fork the RNG so the conversion leaves the random stream untouched, and the run's router
        # noise and dropout match a bf16 run with the same seed (the precision study compares them).
        cuda_devices = [weight.device] if weight.device.type == "cuda" else []
        with torch.random.fork_rng(devices=cuda_devices):
            new = self.linear_class(
                linear.in_features,
                linear.out_features,
                bias=linear.bias is not None,
                params_dtype=weight.dtype,  # master weights stay in their high precision (fp32)
                device=weight.device,
            )
        with torch.no_grad():
            new.weight.copy_(weight)
            if linear.bias is not None:
                new.bias.copy_(linear.bias)
        new.weight.requires_grad_(weight.requires_grad)
        if linear.bias is not None:
            new.bias.requires_grad_(linear.bias.requires_grad)
        new.row_multiple = self.row_multiple
        new.train(linear.training)
        return new

    @staticmethod
    def _log(report: LinearConversionReport) -> None:
        logger.info(
            "low precision: converted {} linear layers, kept {} in high precision",
            len(report.converted),
            len(report.skipped),
        )
        for name in report.converted:
            logger.debug("low precision: converted {}", name)
        for name, reason in report.skipped.items():
            logger.debug("low precision: kept {} ({})", name, reason)
