"""Activation checkpointing: same loss and gradients as the plain model, switchable and tunable from the config."""

from __future__ import annotations

import pytest
import torch

import hale_llm.models  # noqa: F401
from hale_llm.config.sections.model import ModelConfig
from hale_llm.nn.backbones import TransformerBackbone
from hale_llm.nn.blocks import build_blocks


def _cfg(**kw):
    base = dict(d_model=32, n_heads=4, n_layers=4, d_ff=64, max_length=16, norm_type="rms", moe_router="topk")
    return ModelConfig(**{**base, **kw})


def _loss_and_grads(cfg, seed=0):
    torch.manual_seed(seed)
    model = TransformerBackbone(50, cfg).train()
    ids = torch.randint(0, 50, (2, 16))
    loss = model(ids).logsumexp(-1).mean()
    loss.backward()
    return loss.item(), {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


def test_it_is_off_by_default():
    blocks = build_blocks(_cfg(), 4, None)
    assert not any(b.activation_checkpointing for b in blocks)


@pytest.mark.parametrize("every_n, expected", [(1, [True, True, True, True]), (2, [True, False, True, False])])
def test_every_n_picks_which_blocks_are_checkpointed(every_n, expected):
    cfg = _cfg(activation_checkpointing=True, activation_checkpointing_every_n=every_n)
    assert [b.activation_checkpointing for b in build_blocks(cfg, 4, None)] == expected


def test_every_n_below_one_is_rejected():
    with pytest.raises(ValueError, match="at least 1"):
        _cfg(activation_checkpointing_every_n=0)


@pytest.mark.parametrize("ffn_type", ["mlp", "moe"])
def test_loss_and_gradients_match_the_plain_model(ffn_type):
    plain_loss, plain_grads = _loss_and_grads(_cfg(ffn_type=ffn_type))
    ckpt_loss, ckpt_grads = _loss_and_grads(_cfg(ffn_type=ffn_type, activation_checkpointing=True))
    assert ckpt_loss == pytest.approx(plain_loss, abs=1e-6)
    assert plain_grads.keys() == ckpt_grads.keys()
    for name, grad in plain_grads.items():
        torch.testing.assert_close(ckpt_grads[name], grad, atol=1e-5, rtol=1e-4, msg=name)


def test_gradients_match_with_dropout_when_the_random_state_is_preserved():
    plain_loss, plain_grads = _loss_and_grads(_cfg(dropout=0.2))
    ckpt_loss, ckpt_grads = _loss_and_grads(_cfg(dropout=0.2, activation_checkpointing=True))
    assert ckpt_loss == pytest.approx(plain_loss, abs=1e-6)
    for name, grad in plain_grads.items():
        torch.testing.assert_close(ckpt_grads[name], grad, atol=1e-5, rtol=1e-4, msg=name)


def test_evaluation_and_no_grad_take_the_plain_path(monkeypatch):
    calls = []
    import hale_llm.nn.blocks.transformer_block as module

    real = module.checkpoint
    monkeypatch.setattr(module, "checkpoint", lambda *a, **k: calls.append(1) or real(*a, **k))
    model = TransformerBackbone(50, _cfg(activation_checkpointing=True))
    ids = torch.randint(0, 50, (2, 16))
    model.eval()(ids)
    with torch.no_grad():
        model.train()(ids)
    assert calls == []
    model.train()(ids)
    assert len(calls) == 4  # one per block


def test_the_moe_balance_loss_still_trains_the_router():
    model = TransformerBackbone(50, _cfg(ffn_type="moe", activation_checkpointing=True)).train()
    model(torch.randint(0, 50, (2, 16))).mean().backward()
    router = [p for n, p in model.named_parameters() if "router" in n]
    assert router and all(p.grad is not None for p in router)
