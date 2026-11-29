"""FP8 end to end on the four variants it targets, with the fake Transformer Engine (runs on a Mac).

MoE trunk, DeepSeek-V3 MTP (dense and MoE trunk) and the Parcae looped trunk: conversion, a forward
and backward pass inside the FP8 autocast, the DelayedScaling guard, and the lean trainer itself
including checkpoints that load into a plain model and an interrupted run that resumes exactly.
"""

from __future__ import annotations

import math

import pytest
import torch
from fake_transformer_engine import FakeBackend, FakeTELinear
from torch import nn

import hale_llm.models  # noqa: F401  (registers the variants)
from hale_llm.config.schema import load_config
from hale_llm.dataloader.collate import get_collate
from hale_llm.registry import get_loss, get_variant
from hale_llm.training.low_precision import Fp8Precision, RowPaddedLinear, get_low_precision_recipe

VOCAB = 64
CONFIGS = {
    "autoregressive_moe": "configs/autoregressive_moe/nano.yaml",
    "autoregressive_mtp": "configs/autoregressive_mtp/dense_nano.yaml",
    "autoregressive_moe_mtp": "configs/autoregressive_mtp/nano.yaml",
    "autoregressive_moe_looped": "configs/autoregressive_moe_looped/nano.yaml",
}


def _cfg(variant: str, recipe: str = "current"):
    cfg = load_config(CONFIGS[variant])
    assert cfg.variant == variant
    m = cfg.model
    m.d_model, m.n_heads, m.n_layers, m.d_ff, m.dropout = 32, 2, 3, 64, 0.0  # head size 16
    m.moe_hidden_dim, m.mtp_depth, m.mtp_n_layers = 48, 2, 1
    m.loop_prelude_layers = m.loop_recurrent_layers = m.loop_coda_layers = 1
    m.loop_mean_recurrence = 3
    cfg.set_context_window(16)
    cfg.device = "cpu"
    cfg.train.lean.precision = "fp8"
    cfg.train.lean.low_precision.recipe = recipe
    return cfg


def _precision(cfg) -> Fp8Precision:
    settings = cfg.train.lean.low_precision
    return Fp8Precision(
        FakeBackend(), get_low_precision_recipe(settings.recipe), settings, device_type="cpu"
    )


def _batch(cfg, tokenizer, batch_size=3):
    windows = torch.randint(
        0, VOCAB, (batch_size, cfg.model.max_length), generator=torch.Generator().manual_seed(0)
    )
    return get_collate(cfg.variant)(windows, tokenizer=tokenizer)


@pytest.mark.parametrize("variant", list(CONFIGS))
def test_each_variant_converts_and_trains_a_step_in_fp8(variant, tiny_tokenizer):
    cfg = _cfg(variant)
    torch.manual_seed(0)
    model = get_variant(variant)(vocab_size=VOCAB, cfg=cfg)
    precision = _precision(cfg)
    names_before = [name for name, _ in model.named_parameters()]
    model = precision.prepare_model(model)
    assert [name for name, _ in model.named_parameters()] == names_before

    # What stays high precision: the head, every router linear; nothing that is not a Linear is
    # touched.
    modules = dict(model.named_modules())
    converted = [name for name, module in modules.items() if isinstance(module, RowPaddedLinear)]
    assert converted
    for name, module in modules.items():
        if name.endswith("lm_head") or ".router." in name:
            assert type(module) is nn.Linear, name
    if variant.endswith("looped"):
        assert any(".recurrent." in name for name in converted)
    if "mtp" in variant:
        assert any(name.endswith(".proj") and "mtp" in name for name in converted)

    # Forward inside the FP8 region (the fake kernel asserts the shape rule), backward outside it.
    FakeTELinear.calls = []
    model.train()
    with precision.autocast():
        loss = get_loss(variant)(model, _batch(cfg, tiny_tokenizer))
    loss.backward()
    assert math.isfinite(loss.item())
    assert FakeTELinear.calls and all(inside for _, inside in FakeTELinear.calls)
    assert all(
        rows % 16 == 0 for rows, _ in FakeTELinear.calls
    )  # padded, e.g. MTP depth 2: 3 x 14 = 42 -> 48
    assert any(modules[name].weight.grad is not None for name in converted)


def test_delayed_scaling_on_the_looped_trunk_raises_with_the_fix(tiny_tokenizer):
    cfg = _cfg("autoregressive_moe_looped", recipe="delayed")
    model = get_variant(cfg.variant)(vocab_size=VOCAB, cfg=cfg)
    precision = _precision(cfg)
    precision.prepare_model(model).train()
    with pytest.raises(RuntimeError, match="recipe: current"), precision.autocast():
        get_loss(cfg.variant)(model, _batch(cfg, tiny_tokenizer))


@pytest.mark.parametrize(
    "variant", ["autoregressive_moe", "autoregressive_mtp", "autoregressive_moe_mtp"]
)
def test_delayed_scaling_is_fine_where_every_module_runs_once(variant, tiny_tokenizer):
    cfg = _cfg(variant, recipe="delayed")
    model = get_variant(variant)(vocab_size=VOCAB, cfg=cfg)
    precision = _precision(cfg)
    precision.prepare_model(model).train()
    with precision.autocast():
        loss = get_loss(variant)(model, _batch(cfg, tiny_tokenizer))
    loss.backward()


# ----- the lean trainer -----
def _train_cfg(variant, recipe, tmp_path, steps=12):
    cfg = _cfg(variant, recipe)
    cfg.train.steps, cfg.train.epochs, cfg.train.batch_size, cfg.train.lr = steps, None, 3, 3e-3
    cfg.train.resume, cfg.train.log_every = False, 100
    cfg.train.checkpoint_path = str(tmp_path / "ckpt" / "last.pt")
    lean = cfg.train.lean
    lean.save_every, lean.eval_every, lean.keep_best, lean.warmup_steps = 5, 6, 1, 2
    lean.eval_batches = 3  # several validation batches in one region must not trip the guard
    cfg.data.source, cfg.data.n_overfit_copies = "overfit", 12
    cfg.data.overfit_text = "the cat sat on the mat and the dog sat on the log"
    cfg.logging.tensorboard, cfg.logging.log_file = False, None
    cfg.experiment.enabled = False
    return cfg


@pytest.fixture
def fake_fp8(monkeypatch):
    """Make the trainer's Fp8Precision.from_config build the CPU instance with the fake backend."""
    monkeypatch.setattr(
        "hale_llm.training.lean_trainer.Fp8Precision.from_config",
        lambda settings, device, precision="fp8": Fp8Precision(
            FakeBackend(), get_low_precision_recipe(settings.recipe), settings, "cpu"
        ),
    )


@pytest.mark.parametrize(
    "variant,recipe",
    [("autoregressive_moe_looped", "current"), ("autoregressive_moe_mtp", "delayed")],
)
def test_the_lean_trainer_trains_in_fp8_and_saves_plain_checkpoints(
    variant, recipe, fake_fp8, tiny_tokenizer, tmp_path
):
    from hale_llm.training.lean_trainer import train_lean

    cfg = _train_cfg(variant, recipe, tmp_path)
    losses = train_lean(cfg, tokenizer=tiny_tokenizer)
    assert len(losses) == 12 and all(math.isfinite(x) for x in losses)
    assert any(inside for _, inside in FakeTELinear.calls)
    for path in [cfg.train.checkpoint_path, *(tmp_path / "ckpt" / "best").glob("*.pt")]:
        state = torch.load(path, weights_only=False)["model_state_dict"]
        plain = get_variant(variant)(
            vocab_size=VOCAB, cfg=cfg
        )  # no conversion: what chat / sample build
        plain.load_state_dict(state)  # strict


class Interrupted(Exception):
    pass


def test_an_interrupted_fp8_run_resumes_exactly(fake_fp8, tiny_tokenizer, tmp_path):
    from hale_llm.training.lean_trainer import train_lean

    ref = _train_cfg("autoregressive_moe_mtp", "delayed", tmp_path / "ref")
    ref_losses = train_lean(ref, tokenizer=tiny_tokenizer)

    run = _train_cfg("autoregressive_moe_mtp", "delayed", tmp_path / "run")

    def stop_at(step):
        if step == 7:
            raise Interrupted

    with pytest.raises(Interrupted):
        train_lean(run, tokenizer=tiny_tokenizer, on_step=stop_at)
    resume_state = torch.load(tmp_path / "run" / "ckpt" / "resume.pt", weights_only=False)[
        "model_state_dict"
    ]
    assert any(
        key.endswith("._extra_state") and "experts" in key for key in resume_state
    )  # FP8 state kept for resume
    run.train.resume = True
    resumed = train_lean(run, tokenizer=tiny_tokenizer)
    assert resumed == pytest.approx(ref_losses[5:], abs=1e-6)
