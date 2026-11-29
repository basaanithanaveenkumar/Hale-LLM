"""A stand-in for NVIDIA Transformer Engine, so the FP8 plumbing can be tested on a machine without
CUDA.

``FakeTELinear`` behaves like ``te.Linear`` where the trainer depends on it: parameters called
``weight`` and ``bias`` (an empty non-parameter tensor when ``bias=False``), an ``_extra_state``
entry in ``state_dict``, and TE 2.x's shape assertion inside an FP8 region (rows % 8 == 0,
in_features % 16 == 0). Inside an NVFP4 region it asserts the FP4 GEMM rule instead (rows, in and
out features all % 32: cuBLAS needs 16 bytes = 32 FP4 values along every contracted dimension).
Its maths is plain ``F.linear``, so results can be compared exactly with ``nn.Linear``.
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
from enum import Enum
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn

from hale_llm.training.low_precision import LowPrecisionBackend


class FakeTELinear(nn.Module):
    """``te.Linear(in_features, out_features, bias=True, params_dtype=None, device=None)``."""

    fp8_enabled = False  # set by FakeBackend.autocast, like TE's global FP8 state
    recipe = None  # the recipe of the active region (FakeBackend.autocast)
    calls: list[
        tuple[int, bool]
    ] = []  # (rows, inside an FP8 region) of every call, shared by all instances

    def __init__(self, in_features, out_features, bias=True, params_dtype=None, device=None):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.weight = nn.Parameter(
            torch.randn(out_features, in_features, dtype=params_dtype, device=device)
        )
        if bias:
            self.bias = nn.Parameter(torch.randn(out_features, dtype=params_dtype, device=device))
        else:
            self.bias = torch.empty(0)  # what TE does: a plain tensor attribute, not in state_dict
        self.scaling_state = torch.zeros(3)  # stands in for the FP8 scale / amax history

    def forward(self, inp):
        rows = math.prod(inp.shape[:-1])
        if FakeTELinear.fp8_enabled:  # TE 2.x assert_dim_for_fp8_exec
            assert rows % 8 == 0 and inp.shape[-1] % 16 == 0, (
                f"FP8 shape rule violated: {list(inp.shape)}"
            )
        if isinstance(FakeTELinear.recipe, FakeNVFP4BlockScaling):  # fprop / dgrad / wgrad K dims
            assert rows % 32 == 0 and self.in_features % 32 == 0 and self.out_features % 32 == 0, (
                f"FP4 shape rule violated: {list(inp.shape)} -> {self.out_features}"
            )
        FakeTELinear.calls.append((rows, FakeTELinear.fp8_enabled))
        bias = self.bias if isinstance(self.bias, nn.Parameter) else None
        return F.linear(inp, self.weight, bias)

    def get_extra_state(self):
        return self.scaling_state.clone()

    def set_extra_state(self, state):
        self.scaling_state = state.clone()


class FakeFormat(Enum):
    HYBRID = "hybrid"
    E4M3 = "e4m3"


@dataclass
class FakeDelayedScaling:
    fp8_format: FakeFormat = FakeFormat.HYBRID
    amax_history_len: int = 1024
    amax_compute_algo: str = "max"


@dataclass
class FakeFloat8CurrentScaling:
    fp8_format: FakeFormat = FakeFormat.HYBRID


@dataclass
class FakeMXFP8BlockScaling:
    fp8_format: FakeFormat = FakeFormat.E4M3


@dataclass
class FakeNVFP4BlockScaling:
    """The TE >= 2.8 constructor arguments the trainer passes."""

    disable_rht: bool = False
    disable_stochastic_rounding: bool = False
    disable_2d_quantization: bool = False


def fake_recipe_module() -> SimpleNamespace:
    """Like ``transformer_engine.common.recipe``."""
    return SimpleNamespace(
        Format=FakeFormat,
        DelayedScaling=FakeDelayedScaling,
        Float8CurrentScaling=FakeFloat8CurrentScaling,
        MXFP8BlockScaling=FakeMXFP8BlockScaling,
        NVFP4BlockScaling=FakeNVFP4BlockScaling,
    )


class FakeBackend(LowPrecisionBackend):
    """Records every autocast region it opens (``regions``: list of (recipe, group))."""

    def __init__(self, compute_capability=(9, 0), recipe_module=None):
        self._cc = compute_capability
        self._recipes = recipe_module or fake_recipe_module()
        self.regions: list = []
        FakeTELinear.calls = []

    @property
    def linear_class(self):
        return FakeTELinear

    @property
    def recipe_module(self):
        return self._recipes

    @contextlib.contextmanager
    def autocast(self, recipe, amax_reduction_group=None):
        self.regions.append((recipe, amax_reduction_group))
        FakeTELinear.fp8_enabled, FakeTELinear.recipe = True, recipe
        try:
            yield
        finally:
            FakeTELinear.fp8_enabled, FakeTELinear.recipe = False, None

    def compute_capability(self):
        return self._cc
