"""NVFP4 (``train.lean.precision: fp4``) end to end on the four target variants, with the fake
Transformer Engine (runs on a Mac).

MoE trunk, DeepSeek-V3 MTP (dense and MoE trunk) and the Parcae looped trunk: conversion with the
FP4 shape rules, a forward and backward pass inside the NVFP4 autocast (the fake kernel asserts the
FP4 GEMM rule: rows, in and out features % 32), checkpoints that load into a plain model, and the
lean trainer itself.
"""

from __future__ import annotations

import math

import pytest
import torch
from fake_transformer_engine import FakeBackend, FakeNVFP4BlockScaling, FakeTELinear
from torch import nn

import hale_llm.models  # noqa: F401  (registers the variants)
from hale_llm.config.schema import load_config
from hale_llm.dataloader.collate import get_collate
from hale_llm.registry import get_loss, get_variant
from hale_llm.training.low_precision import Fp8Precision, RowPaddedLinear

VOCAB = 64
CONFIGS = {
    "autoregressive_moe": "configs/autoregressive_moe/nano.yaml",
    "autoregressive_mtp": "configs/autoregressive_mtp/dense_nano.yaml",
    "autoregressive_moe_mtp": "configs/autoregressive_mtp/nano.yaml",
    "autoregressive_moe_looped": "configs/autoregressive_moe_looped/nano.yaml",
}


def _cfg(variant: str, exclude=("*lm_head", "*router.*")):
    """A tiny model whose widths are FP4-eligible (multiples of 32), set to precision fp4."""
    cfg = load_config(CONFIGS[variant])
    assert cfg.variant == variant
    m = cfg.model
    m.d_model, m.n_heads, m.n_layers, m.d_ff, m.dropout = 64, 2, 3, 64, 0.0  # head size 32
    m.moe_hidden_dim, m.mtp_depth, m.mtp_n_layers = 96, 2, 1
    m.loop_prelude_layers = m.loop_recurrent_layers = m.loop_coda_layers = 1
    m.loop_mean_recurrence = 3
    cfg.set_context_window(16)
    cfg.device = "cpu"
    cfg.train.lean.precision = "fp4"
    cfg.train.lean.low_precision.recipe = None  # the fp4 default: nvfp4
    cfg.train.lean.low_precision.exclude = list(exclude)
    return cfg


def _precision(cfg, compute_capability=(10, 0)) -> Fp8Precision:
    settings = cfg.train.lean.low_precision
    recipe = Fp8Precision._recipe_for(settings.recipe, cfg.train.lean.precision)
    return Fp8Precision(FakeBackend(compute_capability), recipe, settings, device_type="cpu")


def _batch(cfg, tokenizer, batch_size=3):
    windows = torch.randint(
        0, VOCAB, (batch_size, cfg.model.max_length), generator=torch.Generator().manual_seed(0)
    )
    return get_collate(cfg.variant)(windows, tokenizer=tokenizer)


@pytest.mark.parametrize("variant", list(CONFIGS))
def test_each_variant_converts_and_trains_a_step_in_nvfp4(variant, tiny_tokenizer):
    cfg = _cfg(variant)
    torch.manual_seed(0)
    model = get_variant(variant)(vocab_size=VOCAB, cfg=cfg)
    precision = _precision(cfg)
    assert precision.name == "fp4" and precision.recipe.name == "nvfp4"
    names_before = [name for name, _ in model.named_parameters()]
    model = precision.prepare_model(model)
    assert [name for name, _ in model.named_parameters()] == names_before

    # Every 32-divisible linear is converted, including the per-head projections (head size 32).
    modules = dict(model.named_modules())
    converted = {name for name, module in modules.items() if isinstance(module, RowPaddedLinear)}
    assert any(name.endswith("query_proj") for name in converted)
    for name, module in modules.items():
        if name.endswith("lm_head") or ".router." in name:
            assert type(module) is nn.Linear, name
    if variant.endswith("looped"):
        assert any(".recurrent." in name for name in converted)
    if "mtp" in variant:
        assert any(name.endswith(".proj") and "mtp" in name for name in converted)

    # Forward inside the NVFP4 region (the fake kernel asserts the FP4 rule), backward outside it.
    FakeTELinear.calls = []
    model.train()
    with precision.autocast():
        loss = get_loss(variant)(model, _batch(cfg, tiny_tokenizer))
    loss.backward()
    assert math.isfinite(loss.item())
    assert FakeTELinear.calls and all(inside for _, inside in FakeTELinear.calls)
    assert all(rows % 128 == 0 for rows, _ in FakeTELinear.calls)  # e.g. 3 x 16 = 48 -> 128
    assert isinstance(precision.te_recipe, FakeNVFP4BlockScaling)
    assert any(modules[name].weight.grad is not None for name in converted)

    # The saved weights load strictly into a plain model (chat / sample / eval, no TE).
    plain = get_variant(variant)(vocab_size=VOCAB, cfg=cfg)
    plain.load_state_dict(precision.model_state_dict(model))


def test_the_looped_trunk_runs_its_blocks_repeatedly_in_one_nvfp4_region(tiny_tokenizer):
    cfg = _cfg("autoregressive_moe_looped")
    precision = _precision(cfg)
    model = precision.prepare_model(get_variant(cfg.variant)(vocab_size=VOCAB, cfg=cfg))
    calls = []
    model.backbone.recurrent[0].attn.proj.register_forward_pre_hook(lambda *_: calls.append(1))
    model.train()
    with precision.autocast():
        get_loss(cfg.variant)(model, _batch(cfg, tiny_tokenizer)).backward()
    assert len(calls) > 1 and precision.guard is None  # no one-call-per-region rule for nvfp4


def test_exclude_patterns_keep_the_last_blocks_in_bf16_as_nvidia_recommends():
    cfg = _cfg("autoregressive_moe_looped", exclude=["*lm_head", "*router.*", "backbone.coda.*"])
    model = get_variant(cfg.variant)(vocab_size=VOCAB, cfg=cfg)
    _precision(cfg).prepare_model(model)
    linears = {
        n: m for n, m in model.named_modules() if isinstance(m, (nn.Linear, RowPaddedLinear))
    }
    coda = [m for n, m in linears.items() if n.startswith("backbone.coda.")]
    assert coda and all(type(m) is nn.Linear for m in coda)
    assert any(isinstance(m, RowPaddedLinear) for n, m in linears.items() if ".recurrent." in n)


def test_rtx_blackwell_builds_the_reduced_recipe():
    cfg = _cfg("autoregressive_moe")
    te_recipe = _precision(cfg, compute_capability=(12, 0)).te_recipe
    assert te_recipe == FakeNVFP4BlockScaling(True, True, False)


# ----- the lean trainer -----
@pytest.fixture
def fake_fp4(monkeypatch):
    """Make the trainer's Fp8Precision.from_config build the CPU instance with the fake backend."""

    def build(settings, device, precision="fp8"):
        recipe = Fp8Precision._recipe_for(settings.recipe, precision)
        return Fp8Precision(FakeBackend((10, 0)), recipe, settings, "cpu")

    monkeypatch.setattr("hale_llm.training.lean_trainer.Fp8Precision.from_config", build)


@pytest.mark.parametrize("variant", ["autoregressive_moe_looped", "autoregressive_moe_mtp"])
def test_the_lean_trainer_trains_in_fp4_and_saves_plain_checkpoints(
    variant, fake_fp4, tiny_tokenizer, tmp_path
):
    from hale_llm.training.lean_trainer import train_lean

    cfg = _cfg(variant)
    cfg.train.steps, cfg.train.epochs, cfg.train.batch_size, cfg.train.lr = 6, None, 3, 3e-3
    cfg.train.resume, cfg.train.log_every = False, 100
    cfg.train.checkpoint_path = str(tmp_path / "ckpt" / "last.pt")
    lean = cfg.train.lean
    lean.save_every, lean.eval_every, lean.keep_best, lean.warmup_steps = 3, 3, 1, 1
    lean.eval_batches = 2
    cfg.data.source, cfg.data.n_overfit_copies = "overfit", 12
    cfg.data.overfit_text = "the cat sat on the mat and the dog sat on the log"
    cfg.logging.tensorboard, cfg.logging.log_file = False, None
    cfg.experiment.enabled = False

    losses = train_lean(cfg, tokenizer=tiny_tokenizer)
    assert len(losses) == 6 and all(math.isfinite(x) for x in losses)
    assert any(inside for _, inside in FakeTELinear.calls)
    for path in [cfg.train.checkpoint_path, *(tmp_path / "ckpt" / "best").glob("*.pt")]:
        state = torch.load(path, weights_only=False)["model_state_dict"]
        get_variant(variant)(vocab_size=VOCAB, cfg=cfg).load_state_dict(state)  # strict, plain
