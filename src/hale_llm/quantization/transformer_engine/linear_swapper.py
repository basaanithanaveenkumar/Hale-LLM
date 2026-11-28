"""Replace nn.Linear layers with transformer_engine.pytorch.Linear, keeping the weights."""

from __future__ import annotations

from types import ModuleType

import torch
from torch import nn

from hale_llm.quantization.transformer_engine.extra_state_stripper import ExtraStateStripper


class LinearSwapper:
    """Swap named linears in place for TE linears with the same weights, dtype and device."""

    def __init__(self, te_pytorch: ModuleType) -> None:
        self.te = te_pytorch

    def swap(self, model: nn.Module, names: list[str]) -> None:
        """Replace every module in ``names`` (qualified names from :class:`LinearSelector`)."""
        for name in names:
            parent_name, _, child_name = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, child_name, self._to_te(getattr(parent, child_name)))

    def _to_te(self, linear: nn.Linear) -> nn.Module:
        weight, bias = linear.weight, linear.bias
        # Step 1: same shape, dtype and device (the master weights stay in high precision).
        te_linear = self.te.Linear(
            linear.in_features,
            linear.out_features,
            bias=bias is not None,
            params_dtype=weight.dtype,
            device=weight.device,
        )
        # Step 2: copy the current values; TE's own initialisation would throw them away.
        with torch.no_grad():
            te_linear.weight.copy_(weight)
            if bias is not None:
                te_linear.bias.copy_(bias)
        # Step 3: keep frozen parameters frozen, and the train / eval mode.
        te_linear.weight.requires_grad_(weight.requires_grad)
        if bias is not None:
            te_linear.bias.requires_grad_(bias.requires_grad)
        te_linear.train(linear.training)
        # Step 4: same state-dict keys as nn.Linear, so checkpoints stay plain.
        ExtraStateStripper().install(te_linear)
        return te_linear
