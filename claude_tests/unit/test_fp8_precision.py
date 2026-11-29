"""Fp8Precision: fail-fast checks, autocast nesting, the DelayedScaling guard, checkpoint keys."""

from __future__ import annotations

import builtins

import pytest
import torch
from fake_transformer_engine import FakeBackend, FakeTELinear
from torch import nn

from hale_llm.config.schema import load_config
from hale_llm.config.sections.low_precision import LowPrecisionConfig
from hale_llm.training.low_precision import (
    Fp8Precision,
    TransformerEngineBackend,
    get_low_precision_recipe,
)
from hale_llm.training.mixed_precision import MixedPrecision


def _precision(recipe="current", backend=None, **settings):
    cfg = LowPrecisionConfig(recipe=recipe, **settings)
    return Fp8Precision(
        backend or FakeBackend(), get_low_precision_recipe(recipe), cfg, device_type="cpu"
    )


# ----- fail fast -----
@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_fp8_off_cuda_is_a_clear_error(device):
    with pytest.raises(ValueError, match="CUDA GPU"):
        Fp8Precision.from_config(LowPrecisionConfig(), device, backend=FakeBackend())


def test_fp8_without_a_visible_gpu_is_a_clear_error(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="CUDA GPU"):
        Fp8Precision.from_config(LowPrecisionConfig(), "cuda", backend=FakeBackend())


@pytest.fixture
def fake_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)


def test_an_old_gpu_is_a_clear_error(fake_cuda):
    with pytest.raises(ValueError, match="compute capability >= 8.9"):
        Fp8Precision.from_config(
            LowPrecisionConfig(), "cuda", backend=FakeBackend(compute_capability=(8, 0))
        )


def test_an_unknown_recipe_is_a_value_error(fake_cuda):
    with pytest.raises(ValueError, match="low_precision.recipe"):
        Fp8Precision.from_config(LowPrecisionConfig(recipe="nope"), "cuda", backend=FakeBackend())


def test_a_supported_gpu_builds_bf16_fp8_without_loss_scaling(fake_cuda):
    precision = Fp8Precision.from_config(LowPrecisionConfig(), "cuda", backend=FakeBackend((8, 9)))
    assert precision.name == "fp8" and precision.dtype == torch.bfloat16
    assert not precision.scaler.is_enabled() and precision.amax_reduction_group is None


def test_missing_transformer_engine_is_a_clear_error(monkeypatch):
    real_import = builtins.__import__

    def no_te(name, *args, **kwargs):
        if name.startswith("transformer_engine"):
            raise ImportError("No module named 'transformer_engine'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_te)
    with pytest.raises(ValueError, match="Transformer Engine"):
        TransformerEngineBackend.load()


def test_mixed_precision_refuses_fp8():
    with pytest.raises(ValueError, match="Fp8Precision.from_config"):
        MixedPrecision.from_setting("fp8", "cpu")


# ----- autocast -----
def test_te_autocast_runs_inside_bf16_autocast_with_the_built_recipe():
    backend = FakeBackend()
    precision = _precision("delayed", backend, amax_history_len=8)
    with precision.autocast():
        assert torch.is_autocast_enabled("cpu") and FakeTELinear.fp8_enabled
        assert (torch.randn(2, 2) @ torch.randn(2, 2)).dtype == torch.bfloat16
    assert not FakeTELinear.fp8_enabled and not torch.is_autocast_enabled("cpu")
    ((recipe, group),) = backend.regions
    assert recipe.amax_history_len == 8 and group is None


class TE_choice:
    """A fake ``transformer_engine.pytorch`` with or without the TE >= 2.9 ``autocast`` name."""

    def __init__(self, new_api):
        self.seen = []
        if new_api:
            self.autocast = lambda **kw: self.seen.append(("autocast", kw))
        self.fp8_autocast = lambda **kw: self.seen.append(("fp8_autocast", kw))


@pytest.mark.parametrize(
    "new_api,expected",
    [
        (True, ("autocast", {"enabled": True, "recipe": "R", "amax_reduction_group": "G"})),
        (False, ("fp8_autocast", {"enabled": True, "fp8_recipe": "R", "fp8_group": "G"})),
    ],
)
def test_the_te_autocast_name_is_feature_detected(new_api, expected):
    te = TE_choice(new_api)
    TransformerEngineBackend(te, None).autocast("R", "G")
    assert te.seen == [expected]


# ----- one call per module per region (DelayedScaling) -----
class Looped(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = nn.Linear(16, 16)

    def forward(self, x, loops=3):
        for _ in range(loops):
            x = self.block(x)
        return x


def test_delayed_scaling_refuses_a_module_called_twice_while_training():
    precision = _precision("delayed")
    model = precision.prepare_model(Looped())
    with pytest.raises(RuntimeError, match="block ran more than once.*recipe: current"):
        with precision.autocast():
            model(torch.randn(16, 16))


def test_delayed_scaling_allows_one_call_per_region_and_repeats_in_validation():
    precision = _precision("delayed")
    model = precision.prepare_model(Looped())
    for _ in range(2):  # micro-batches: each is its own region
        with precision.autocast():
            model(torch.randn(16, 16), loops=1)
    with torch.no_grad(), precision.autocast():  # TE does not update delayed scales without grad
        model(torch.randn(16, 16))


def test_current_scaling_allows_repeated_calls():
    precision = _precision("current")
    model = precision.prepare_model(Looped())
    with precision.autocast():
        model(torch.randn(16, 16)).float().sum().backward()
    assert precision.guard is None


# ----- checkpoints -----
class WithOtherExtraState(nn.Module):
    """A converted linear plus a module whose extra state must survive (like the MTP assigner)."""

    class Counter(nn.Module):
        def get_extra_state(self):
            return {"seen": 3}

        def set_extra_state(self, state):
            self.state = state

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(16, 32)
        self.head = nn.Linear(32, 5)
        self.counter = self.Counter()


def test_saved_weights_use_plain_keys_and_load_into_an_unconverted_model():
    torch.manual_seed(0)
    precision = _precision("current")
    model = precision.prepare_model(WithOtherExtraState())
    assert "proj._extra_state" in model.state_dict()
    saved = precision.model_state_dict(model)
    plain = WithOtherExtraState()
    assert (
        set(saved)
        == set(plain.state_dict())
        == {"proj.weight", "proj.bias", "head.weight", "head.bias", "counter._extra_state"}
    )
    plain.load_state_dict(saved)  # strict, as inference/session.py does
    x = torch.randn(4, 16)
    torch.testing.assert_close(plain.head(plain.proj(x)), model.head(model.proj(x)))


def test_resume_restores_the_fp8_state_and_tolerates_its_absence():
    precision = _precision("current")
    source = precision.prepare_model(WithOtherExtraState())
    source.proj.scaling_state = torch.tensor([1.0, 2.0, 3.0])
    target = precision.prepare_model(WithOtherExtraState())
    precision.load_model_state(target, source.state_dict())  # FP8 -> FP8 resume
    assert torch.equal(target.proj.scaling_state, torch.tensor([1.0, 2.0, 3.0]))
    assert torch.equal(target.proj.weight, source.proj.weight)
    precision.load_model_state(
        target, precision.model_state_dict(source)
    )  # written without TE state


def test_resume_still_rejects_real_key_mismatches():
    precision = _precision("current")
    target = precision.prepare_model(WithOtherExtraState())
    state = precision.model_state_dict(target)
    state.pop("head.weight")
    state["mystery"] = torch.zeros(1)
    with pytest.raises(RuntimeError, match="head.weight.*mystery"):
        precision.load_model_state(target, state)


def test_default_precisions_keep_the_model_and_state_untouched():
    mixed = MixedPrecision.from_setting("bf16", "cpu")
    model = WithOtherExtraState()
    assert mixed.prepare_model(model) is model and type(model.proj) is nn.Linear
    assert list(mixed.model_state_dict(model)) == list(model.state_dict())


# ----- config -----
def test_fp8_config_defaults_and_inheritance():
    cfg = load_config("configs/precision_study/fp8.yaml")
    assert cfg.train.lean.precision == "fp8" and cfg.device == "cuda"
    assert cfg.train.lean.low_precision.recipe == "delayed"
    assert cfg.train.lean.low_precision.exclude == ["*lm_head", "*router.*"]
    looped = load_config("configs/autoregressive_moe_looped/nano_fp8.yaml")
    assert (
        looped.variant == "autoregressive_moe_looped"
        and looped.train.lean.low_precision.recipe == "current"
    )
    assert looped.model.loop_mean_recurrence == 8  # inherited from nano.yaml
    mtp = load_config("configs/autoregressive_mtp/nano_fp8.yaml")
    assert (
        mtp.variant == "autoregressive_moe_mtp"
        and mtp.train.lean.precision == "fp8"
        and mtp.device == "cuda"
    )


@pytest.mark.parametrize(
    "path",
    [
        "configs/precision_study/fp8.yaml",
        "configs/autoregressive_moe_looped/nano_fp8.yaml",
        "configs/autoregressive_mtp/nano_fp8.yaml",
    ],
)
def test_fp8_config_dims_are_multiples_of_16(path):
    m = load_config(path).model
    head_size = m.d_model // m.n_heads
    assert m.d_model % 16 == 0 and m.d_ff % 16 == 0 and head_size % 16 == 0
    assert m.moe_hidden_dim is None or m.moe_hidden_dim % 16 == 0


def test_fp8_with_torchtitan_is_rejected():
    from hale_llm.config.sections.train import TrainConfig

    with pytest.raises(ValueError, match="only supported by train.trainer: lean"):
        TrainConfig(trainer="torchtitan", lean={"precision": "fp8"})


def test_unknown_low_precision_keys_are_rejected():
    with pytest.raises(ValueError):
        LowPrecisionConfig(recipes="delayed")
