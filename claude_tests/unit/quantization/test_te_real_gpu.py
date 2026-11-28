"""The ``te_*`` recipes on the real Transformer Engine; skipped unless TE and a capable GPU are present."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from hale_llm.quantization import LowPrecisionUnavailableError
from hale_llm.quantization.transformer_engine import TeFp8, TeMxfp8, TeNvfp4


def _converter_or_skip(factory):
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    pytest.importorskip("transformer_engine.pytorch")
    converter = factory()
    try:
        converter.check_supported("cuda")
    except LowPrecisionUnavailableError as error:
        pytest.skip(str(error))
    return converter


@pytest.mark.parametrize(
    "factory",
    [TeFp8, lambda: TeFp8(scaling="delayed"), lambda: TeFp8(scaling="block"), TeMxfp8, TeNvfp4],
)
def test_real_te_trains_and_keeps_plain_state_dict_keys(factory):
    converter = _converter_or_skip(factory)
    torch.manual_seed(0)
    plain = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 128)).cuda()
    model = converter.convert(
        nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 128)).cuda()
    )
    assert type(model[0]) is not nn.Linear
    # The invariant: same keys, strict round trip both ways.
    assert list(model.state_dict()) == list(plain.state_dict())
    model.load_state_dict(plain.state_dict(), strict=True)
    plain.load_state_dict(model.state_dict(), strict=True)
    # One step under the recipe, bf16 autocast for the rest (as the lean trainer does).
    x = torch.randn(128, 128, device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16), converter.forward_context():
        loss = model(x).float().pow(2).mean()
    loss.backward()
    assert torch.isfinite(loss)
    assert model[0].weight.grad is not None and torch.isfinite(model[0].weight.grad).all()
