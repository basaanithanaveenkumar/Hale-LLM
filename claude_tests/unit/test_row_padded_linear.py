"""Row padding: any number of token rows (0, odd, ...) gives exactly the nn.Linear result."""

from __future__ import annotations

import pytest
import torch
from fake_transformer_engine import FakeBackend, FakeTELinear
from torch import nn

from hale_llm.training.low_precision import LowPrecisionLinearConverter


def _pair(bias=True, row_multiple=16):
    torch.manual_seed(0)
    reference = nn.Linear(32, 48, bias=bias)
    root = nn.Sequential(nn.Linear(32, 48, bias=bias))
    root[0].load_state_dict(reference.state_dict())
    LowPrecisionLinearConverter(FakeTELinear, (), 16, row_multiple).convert(root)
    return reference, root[0]


@pytest.mark.parametrize(
    "shape", [(0, 32), (1, 32), (7, 32), (13, 32), (16, 32), (24, 32), (3, 5, 32), (2, 0, 32)]
)
@pytest.mark.parametrize("bias", [True, False])
def test_output_and_gradients_equal_an_unpadded_linear(shape, bias):
    reference, padded = _pair(bias)
    backend = FakeBackend()
    x = torch.randn(*shape)
    x_ref, x_pad = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
    expected = reference(x_ref)
    with backend.autocast(None):  # the fake asserts TE's rows % 8 rule in here
        got = padded(x_pad)
    assert got.shape == expected.shape
    torch.testing.assert_close(got, expected)
    upstream = torch.randn_like(expected)
    expected.backward(upstream)
    got.backward(upstream)
    torch.testing.assert_close(x_pad.grad, x_ref.grad)
    torch.testing.assert_close(padded.weight.grad, reference.weight.grad)
    if bias:
        torch.testing.assert_close(padded.bias.grad, reference.bias.grad)


def test_kernel_sees_rows_padded_to_the_multiple_and_skips_empty_inputs():
    _, padded = _pair(row_multiple=32)
    backend = FakeBackend()
    with backend.autocast(None):
        padded(torch.randn(13, 32))
        padded(torch.randn(32, 32))
        padded(torch.randn(0, 32))
    assert FakeTELinear.calls == [
        (32, True),
        (32, True),
    ]  # 13 -> 32; 32 unchanged; 0 never reaches the kernel


def test_without_padding_the_fake_kernel_rejects_odd_rows():
    linear = FakeTELinear(32, 48)
    with FakeBackend().autocast(None), pytest.raises(AssertionError, match="shape rule"):
        linear(torch.randn(13, 32))
