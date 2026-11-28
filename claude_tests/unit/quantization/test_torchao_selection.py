"""Shared torchao-recipe helpers: which linears are chosen, how they are swapped, row padding."""

import subprocess
import sys

import pytest
import torch
from torch import nn

from hale_llm.quantization import LOW_PRECISION_REGISTRY
from hale_llm.quantization.torchao.linear_selector import LinearSelector
from hale_llm.quantization.torchao.row_padding import RowPadding


class _Marked(nn.Linear):
    """Stand-in for a converted layer: an nn.Linear subclass reusing the original parameters."""

    @classmethod
    def build(cls, linear: nn.Linear) -> "_Marked":
        new = cls(
            linear.in_features, linear.out_features, bias=linear.bias is not None, device="meta"
        )
        new.weight, new.bias = linear.weight, linear.bias
        return new


class _Toy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.block = nn.ModuleDict(
            {"up": nn.Linear(32, 64), "down": nn.Linear(64, 32), "odd": nn.Linear(32, 20)}
        )
        self.router = nn.Linear(32, 4)
        self.lm_head = nn.Linear(32, 64, bias=False)


def test_selects_divisible_linears_and_skips_by_name_and_shape():
    model = _Toy()
    eligible = LinearSelector(["lm_head"], 32, "test").select(model)
    assert set(eligible) == {id(model.block["up"]), id(model.block["down"])}


def test_skip_modules_is_a_substring_match_and_can_be_empty():
    model = _Toy()
    assert id(model.block["up"]) not in LinearSelector(["block.up"], 16, "test").select(model)
    assert id(model.lm_head) in LinearSelector([], 16, "test").select(model)


def test_already_converted_subclasses_are_left_alone():
    model = _Toy()
    model.block["up"] = _Marked.build(model.block["up"])
    assert id(model.block["up"]) not in LinearSelector([], 16, "test").select(model)


def test_swap_keeps_state_dict_keys_and_parameters():
    model = _Toy()
    keys, params = list(model.state_dict()), [id(p) for p in model.parameters()]
    selector = LinearSelector(["lm_head"], 32, "test")
    LinearSelector.swap(model, selector.select(model), _Marked.build)
    assert isinstance(model.block["up"], _Marked) and isinstance(model.block["down"], _Marked)
    assert type(model.block["odd"]) is nn.Linear and type(model.lm_head) is nn.Linear
    assert list(model.state_dict()) == keys
    assert [id(p) for p in model.parameters()] == params


def test_a_shared_linear_is_converted_once_on_every_path():
    """Looped backbones reuse blocks: every path must see the same converted module."""
    shared = nn.Linear(32, 32)
    model = nn.Module()
    model.first = nn.Sequential(shared)
    model.second = nn.Sequential(shared)
    model.again = shared
    LinearSelector.swap(model, LinearSelector([], 32, "test").select(model), _Marked.build)
    assert isinstance(model.first[0], _Marked)
    assert model.first[0] is model.second[0] is model.again
    assert model.again.weight is shared.weight


def test_a_shared_linear_is_skipped_if_any_of_its_names_matches():
    shared = nn.Linear(32, 32)
    model = nn.Module()
    model.body = nn.Sequential(shared)
    model.lm_head = shared
    assert LinearSelector(["lm_head"], 32, "test").select(model) == {}


def test_a_root_linear_is_returned_converted():
    root = nn.Linear(32, 32)
    out = LinearSelector.swap(root, LinearSelector([], 32, "test").select(root), _Marked.build)
    assert isinstance(out, _Marked) and out.weight is root.weight


@pytest.mark.parametrize("rows", [1, 31, 32, 37, 64])
def test_row_padding_gives_the_same_result_and_shape(rows):
    weight = torch.randn(8, 16)
    seen = []

    def matmul(x_2d):
        seen.append(x_2d.shape[0])
        return x_2d @ weight.t()

    x = torch.randn(rows, 16, requires_grad=True)
    out = RowPadding(32).run(x.unsqueeze(0), matmul)
    assert out.shape == (1, rows, 8)
    assert seen[0] % 32 == 0
    torch.testing.assert_close(out[0], x @ weight.t())
    out.sum().backward()
    assert x.grad.shape == x.shape


def test_row_padding_rejects_a_bad_multiple():
    with pytest.raises(ValueError):
        RowPadding(0)


def test_the_three_recipes_are_registered():
    assert {"torchao_fp8", "torchao_mxfp8", "torchao_nvfp4"} <= set(LOW_PRECISION_REGISTRY.items)


def test_the_package_imports_without_torchao():
    """torchao is optional: blocking it must not break `import hale_llm.quantization`."""
    code = (
        "import sys; sys.modules['torchao'] = None\n"
        "import hale_llm.quantization as q\n"
        "assert 'torchao_mxfp8' in q.LOW_PRECISION_REGISTRY.items\n"
        "from hale_llm.quantization import LowPrecisionUnavailableError\n"
        "from hale_llm.quantization.torchao import TorchaoNVFP4\n"
        "try:\n"
        "    TorchaoNVFP4().check_supported('cuda')\n"
        "except LowPrecisionUnavailableError as e:\n"
        "    assert 'uv sync --extra lowp' in str(e)\n"
        "else:\n"
        "    raise SystemExit('expected LowPrecisionUnavailableError')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=300
    )
    assert result.returncode == 0, result.stderr[-2000:]
