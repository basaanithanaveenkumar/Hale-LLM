"""The nn.Linear -> low-precision converter: what it converts, keeps, and preserves."""

from __future__ import annotations

import pytest
import torch
from fake_transformer_engine import FakeTELinear
from torch import nn

from hale_llm.config.sections.low_precision import LowPrecisionConfig
from hale_llm.nn.blocks.feed_forward import FeedForward
from hale_llm.nn.moe.deepseek_moe import DeepseekMoE
from hale_llm.optim.parameter_groups import split_parameters
from hale_llm.training.low_precision import LowPrecisionLinearConverter, RowPaddedLinear

DEFAULT_EXCLUDE = LowPrecisionConfig().exclude


class Tiny(nn.Module):
    """A head, a router, a swiglu FFN with its own `gate`, an odd-sized linear and a tied head."""

    def __init__(self):
        super().__init__()
        self.token_emb = nn.Embedding(50, 32)
        self.ffn = FeedForward(32, 64, activation="swiglu")  # up, down, gate: all convertible
        self.moe = DeepseekMoE(
            32, 48, n_routed_experts=2, top_k=1
        )  # router.gate / router.noise_gate stay
        self.odd = nn.Linear(32, 10)  # 10 is not a multiple of 16
        self.lm_head = nn.Linear(32, 50, bias=False)
        self.tied = nn.Linear(32, 48, bias=False)
        self.tied_twin = nn.Embedding(48, 32)
        self.tied.weight = self.tied_twin.weight  # [48, 32] shared


def _convert(model, exclude=DEFAULT_EXCLUDE):
    return LowPrecisionLinearConverter(FakeTELinear, exclude, 16, 16).convert(model)


def test_converts_hidden_linears_and_keeps_head_router_odd_and_tied():
    model = Tiny()
    report = _convert(model)
    assert set(report.converted) == {
        "ffn.up",
        "ffn.down",
        "ffn.gate",
        *(
            f"moe.{kind}_experts.{i}.w{j}"
            for kind, n in (("shared", 1), ("routed", 2))
            for i in range(n)
            for j in (1, 2, 3)
        ),
    }
    assert set(report.skipped) == {
        "moe.router.gate",
        "moe.router.noise_gate",
        "odd",
        "lm_head",
        "tied",
    }
    assert (
        "excluded" in report.skipped["lm_head"] and "excluded" in report.skipped["moe.router.gate"]
    )
    assert "multiple of 16" in report.skipped["odd"] and "tied" in report.skipped["tied"]
    assert isinstance(model.ffn.gate, RowPaddedLinear) and isinstance(model.ffn.gate, FakeTELinear)
    assert type(model.moe.router.gate) is nn.Linear and type(model.lm_head) is nn.Linear


def test_dropping_the_head_pattern_puts_a_16_divisible_head_in_low_precision():
    model = Tiny()
    report = _convert(model, exclude=["*router.*"])
    assert (
        "multiple of 16" in report.skipped["lm_head"]
    )  # vocab 50: the kernel shape rule still applies
    model.lm_head = nn.Linear(32, 64, bias=False)
    _convert(model, exclude=["*router.*"])
    assert isinstance(model.lm_head, RowPaddedLinear)


def test_parameter_names_values_and_flags_are_preserved():
    torch.manual_seed(0)
    model = Tiny()
    model.ffn.up.weight.requires_grad_(False)
    model.eval()
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    grads_before = {name: p.requires_grad for name, p in model.named_parameters()}
    _convert(model)
    after = dict(model.named_parameters())
    assert list(after) == list(before)
    for name, value in before.items():
        assert torch.equal(after[name], value), name
        assert after[name].requires_grad == grads_before[name], name
        assert after[name].dtype == torch.float32  # master weights stay fp32
    assert not model.ffn.up.training


@pytest.mark.parametrize("optimizer_split", [split_parameters])
def test_the_optimizer_split_is_unchanged(optimizer_split):
    model = Tiny()
    hidden_before, others_before = optimizer_split(model.named_parameters())
    names = {id(p): n for n, p in model.named_parameters()}
    hidden_names = [names[id(p)] for p in hidden_before]
    other_names = [names[id(p)] for p in others_before]
    _convert(model)
    hidden_after, others_after = optimizer_split(model.named_parameters())
    names = {id(p): n for n, p in model.named_parameters()}
    assert [names[id(p)] for p in hidden_after] == hidden_names
    assert [names[id(p)] for p in others_after] == other_names


def test_a_module_reachable_under_two_names_stays_shared():
    shared = nn.Linear(32, 32)
    root = nn.Module()
    root.a, root.b = nn.Sequential(shared), nn.Sequential(shared)
    report = _convert(root)
    assert root.a[0] is root.b[0] and isinstance(root.a[0], RowPaddedLinear)
    assert list(report.converted) == ["a.0"]


def test_bias_free_linears_stay_bias_free():
    root = nn.Sequential(nn.Linear(16, 16, bias=False))
    _convert(root)
    assert [n for n, _ in root.named_parameters()] == ["0.weight"]


def test_conversion_leaves_the_random_stream_untouched():
    # Regression: te.Linear draws its own initial weights (FakeTELinear: torch.randn), which would
    # shift router noise / dropout away from a bf16 run with the same seed (the precision study).
    torch.manual_seed(0)
    model = Tiny()
    expected = torch.rand(4)
    torch.manual_seed(0)
    model = Tiny()
    _convert(model)
    torch.testing.assert_close(torch.rand(4), expected)
