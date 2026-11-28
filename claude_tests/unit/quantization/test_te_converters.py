"""Transformer Engine recipes against a fake ``transformer_engine`` package (TE needs CUDA).

The fake mirrors the TE 2.x API the converters touch: ``te.pytorch.Linear`` (an nn.Linear
that adds ``_extra_state`` to its state dict), ``te.pytorch.autocast(enabled, recipe)``,
the ``is_*_available(return_reason=True)`` probes and the recipe classes.
"""

from __future__ import annotations

import contextlib
import sys
import types

import pytest
import torch
from torch import nn

import hale_llm.models  # noqa: F401  (registers the variants)
from hale_llm.config.load import load_config
from hale_llm.config.sections.low_precision import LowPrecisionConfig
from hale_llm.quantization import LowPrecisionUnavailableError, build_low_precision
from hale_llm.quantization.transformer_engine import TeFp8, TeMxfp8, TeNvfp4
from hale_llm.registry import get_loss, get_variant


# ----------------------------------------------------------------------------- the fake TE
class _Recipe:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


def _recipe_class(name):
    return type(name, (_Recipe,), {})


class _FakeTeLinear(nn.Linear):
    """Like te.pytorch.Linear: same weight / bias names, plus an ``_extra_state`` entry."""

    def __init__(self, in_features, out_features, bias=True, params_dtype=None, device=None):
        super().__init__(in_features, out_features, bias=bias, dtype=params_dtype, device=device)
        self.loaded_extra_state = None

    def get_extra_state(self):
        return torch.tensor([1.0])

    def set_extra_state(self, state):
        self.loaded_extra_state = state


def _fake_te(available=True, new_autocast=True):
    """Build ``transformer_engine`` with ``.pytorch`` and ``.common.recipe`` submodules."""
    root = types.ModuleType("transformer_engine")
    pytorch = types.ModuleType("transformer_engine.pytorch")
    common = types.ModuleType("transformer_engine.common")
    recipe = types.ModuleType("transformer_engine.common.recipe")
    pytorch.Linear = _FakeTeLinear
    pytorch.entered = []  # recipes the autocast was entered with, in order

    @contextlib.contextmanager
    def autocast(enabled=True, recipe=None):
        pytorch.entered.append(recipe)
        yield

    @contextlib.contextmanager
    def fp8_autocast(enabled=True, fp8_recipe=None):
        pytorch.entered.append(fp8_recipe)
        yield

    if new_autocast:
        pytorch.autocast = autocast
    pytorch.fp8_autocast = fp8_autocast
    for probe in (
        "is_fp8_available",
        "is_fp8_block_scaling_available",
        "is_mxfp8_available",
        "is_nvfp4_available",
    ):
        setattr(
            pytorch,
            probe,
            lambda return_reason=False: (
                available,
                "" if available else "Device compute capability 8.0 too old",
            ),
        )
    recipe.Format = types.SimpleNamespace(HYBRID="HYBRID", E4M3="E4M3")
    for name in (
        "DelayedScaling",
        "Float8CurrentScaling",
        "Float8BlockScaling",
        "MXFP8BlockScaling",
        "NVFP4BlockScaling",
    ):
        setattr(recipe, name, _recipe_class(name))
    root.pytorch, root.common, common.recipe = pytorch, common, recipe
    return {
        "transformer_engine": root,
        "transformer_engine.pytorch": pytorch,
        "transformer_engine.common": common,
        "transformer_engine.common.recipe": recipe,
    }


@pytest.fixture
def te(monkeypatch):
    modules = _fake_te()
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    return modules["transformer_engine.pytorch"]


class _Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = nn.Linear(32, 64)
        self.down = nn.Linear(64, 32, bias=False)
        self.odd = nn.Linear(32, 10)  # 10 is not a multiple of 16
        self.lm_head = nn.Linear(32, 48, bias=False)

    def forward(self, x):
        h = self.down(torch.relu(self.up(x)))
        return self.lm_head(h) + self.odd(h).sum(-1, keepdim=True)


# ----------------------------------------------------------------------------- selection and copying
def test_eligible_linears_are_swapped_and_the_rest_are_kept(te):
    model = TeFp8(skip_modules=["lm_head"]).convert(_Tiny())
    assert isinstance(model.up, _FakeTeLinear) and isinstance(model.down, _FakeTeLinear)
    assert type(model.odd) is nn.Linear and type(model.lm_head) is nn.Linear


def test_mxfp8_needs_multiples_of_32(te):
    model = nn.Sequential(nn.Linear(32, 64), nn.Linear(64, 48))
    TeMxfp8().convert(model)
    assert isinstance(model[0], _FakeTeLinear) and type(model[1]) is nn.Linear


def test_tied_weights_are_never_swapped(te):
    model = nn.Sequential(nn.Linear(32, 32, bias=False), nn.Linear(32, 32, bias=False))
    model[1].weight = model[0].weight
    TeFp8().convert(model)
    assert all(type(m) is nn.Linear for m in model)


def test_weights_bias_dtype_device_and_requires_grad_are_preserved(te):
    torch.manual_seed(0)
    model = _Tiny().to(torch.bfloat16)
    model.up.weight.requires_grad_(False)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    TeFp8(skip_modules=["lm_head"]).convert(model)
    for key, value in model.state_dict().items():
        assert torch.equal(value, before[key]) and value.dtype == torch.bfloat16
    assert model.up.weight.requires_grad is False and model.up.bias.requires_grad is True


def test_converting_twice_does_not_rewrap(te):
    model = TeFp8().convert(_Tiny())
    up = model.up
    TeFp8().convert(model)
    assert model.up is up


# ----------------------------------------------------------------------------- the state-dict invariant
def test_state_dict_keys_match_the_unconverted_model(te):
    plain_keys = list(_Tiny().state_dict())
    model = TeFp8().convert(_Tiny())
    assert list(model.state_dict()) == plain_keys
    assert "up._extra_state" not in model.state_dict()


def test_plain_checkpoint_loads_strictly_into_a_converted_model_and_back(te):
    plain = _Tiny()
    converted = TeFp8().convert(_Tiny())
    converted.load_state_dict(plain.state_dict(), strict=True)
    assert torch.equal(converted.up.weight, plain.up.weight)
    fresh = _Tiny()
    fresh.load_state_dict(converted.state_dict(), strict=True)
    assert torch.equal(fresh.down.weight, plain.down.weight)


def test_strict_loading_still_reports_a_genuinely_missing_weight(te):
    converted = TeFp8().convert(_Tiny())
    state = _Tiny().state_dict()
    del state["up.weight"]
    with pytest.raises(RuntimeError, match="up.weight"):
        converted.load_state_dict(state, strict=True)


def test_a_checkpoint_with_extra_state_still_restores_it(te):
    converted = TeFp8().convert(_Tiny())
    state = dict(converted.state_dict(), **{"up._extra_state": torch.tensor([7.0])})
    converted.load_state_dict(state, strict=True)
    assert torch.equal(converted.up.loaded_extra_state, torch.tensor([7.0]))


# ----------------------------------------------------------------------------- recipes and autocast
@pytest.mark.parametrize(
    "converter, recipe_name, kwargs",
    [
        (lambda: TeFp8(), "Float8CurrentScaling", {"fp8_format": "HYBRID"}),
        (lambda: TeFp8(scaling="delayed"), "DelayedScaling", {"fp8_format": "HYBRID"}),
        (lambda: TeFp8(scaling="block"), "Float8BlockScaling", {}),
        (lambda: TeMxfp8(), "MXFP8BlockScaling", {}),
        (lambda: TeNvfp4(), "NVFP4BlockScaling", {}),
    ],
)
def test_forward_context_enters_te_autocast_with_the_recipe(te, converter, recipe_name, kwargs):
    converter = converter()
    with converter.forward_context():
        pass
    with converter.forward_context():
        pass
    assert [type(r).__name__ for r in te.entered] == [recipe_name, recipe_name]
    assert te.entered[0] is te.entered[1]  # built once, reused
    assert te.entered[0].kwargs == kwargs


def test_older_te_without_autocast_falls_back_to_fp8_autocast(monkeypatch):
    modules = _fake_te(new_autocast=False)
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    with TeFp8().forward_context():
        pass
    assert type(modules["transformer_engine.pytorch"].entered[0]).__name__ == "Float8CurrentScaling"


def test_unknown_scaling_is_rejected():
    with pytest.raises(ValueError, match="block"):
        TeFp8(scaling="tensorwise")


# ----------------------------------------------------------------------------- check_supported
@pytest.mark.parametrize("recipe", ["te_fp8", "te_mxfp8", "te_nvfp4"])
@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_check_supported_refuses_cpu_and_mps(te, recipe, device):
    with pytest.raises(LowPrecisionUnavailableError, match="NVIDIA GPU"):
        build_low_precision(LowPrecisionConfig(recipe=recipe), device)


def test_check_supported_explains_how_to_install_te_when_it_is_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "transformer_engine", None)  # None makes the import fail
    monkeypatch.setitem(sys.modules, "transformer_engine.pytorch", None)
    with pytest.raises(LowPrecisionUnavailableError, match="Transformer Engine is not importable"):
        build_low_precision(LowPrecisionConfig(recipe="te_fp8"), "cuda")


def test_check_supported_passes_te_reason_on_an_old_gpu(monkeypatch):
    for name, module in _fake_te(available=False).items():
        monkeypatch.setitem(sys.modules, name, module)
    with pytest.raises(LowPrecisionUnavailableError, match="compute capability 8.0"):
        build_low_precision(LowPrecisionConfig(recipe="te_mxfp8"), "cuda:0")


def test_build_passes_options_and_skip_modules(te):
    converter = build_low_precision(
        LowPrecisionConfig(recipe="te_fp8", skip_modules=["router"], options={"scaling": "block"}),
        "cuda",
    )
    assert (
        isinstance(converter, TeFp8)
        and converter.scaling == "block"
        and converter.skip_modules == ["router"]
    )


@pytest.mark.parametrize("path", ["te_fp8", "te_mxfp8", "te_nvfp4"])
def test_the_configs_load_and_name_their_recipe(path):
    cfg = load_config(f"configs/low_precision/{path}.yaml")
    assert cfg.train.lean.low_precision.recipe == path
    assert cfg.train.lean.precision == "bf16"
    assert cfg.variant == "autoregressive_moe_looped"


# ----------------------------------------------------------------------------- one training step
def test_a_tiny_looped_moe_model_trains_one_step_with_the_fake(te):
    cfg = load_config("configs/low_precision/te_fp8.yaml")
    cfg.set_context_window(16)
    m = cfg.model
    m.d_model, m.n_heads, m.d_ff, m.dropout, m.moe_hidden_dim, m.moe_router = (
        32,
        4,
        64,
        0.0,
        48,
        "topk",
    )
    m.n_layers, m.loop_prelude_layers, m.loop_recurrent_layers, m.loop_coda_layers = 3, 1, 1, 1
    m.loop_mean_recurrence, m.loop_sampling = 2, "fixed"
    torch.manual_seed(0)
    model = get_variant(cfg.variant)(vocab_size=40, cfg=cfg)
    plain_keys = list(model.state_dict())
    converter = TeFp8(skip_modules=["lm_head"])
    model = converter.convert(model).train()
    assert any(isinstance(mod, _FakeTeLinear) for mod in model.modules())
    assert list(model.state_dict()) == plain_keys

    ids = torch.randint(0, 40, (2, 16), generator=torch.Generator().manual_seed(1))
    labels = torch.cat([ids[:, 1:], torch.full((2, 1), -100)], dim=1)
    batch = {
        "input_ids": ids,
        "attention_mask": torch.ones_like(ids),
        "labels": labels,
        "pad_token_id": None,
    }
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    te_linear = next(mod for mod in model.modules() if isinstance(mod, _FakeTeLinear))
    before = te_linear.weight.detach().clone()
    with converter.forward_context():
        loss = get_loss(cfg.variant)(model, batch)
    loss.backward()
    optimizer.step()
    assert torch.isfinite(loss) and te.entered
    assert not torch.equal(te_linear.weight, before)
