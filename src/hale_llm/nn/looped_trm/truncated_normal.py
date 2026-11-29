"""The weight initialisation of the Tiny Recursive Model (official code, ``models/common.py`` and ``models/layers.py``).

``trunc_normal_init_`` is a port of the function of the same name in ``models/common.py`` of
github.com/SamsungSAILMontreal/TinyRecursiveModels, itself a PyTorch version of JAX's truncated normal: unlike
``torch.nn.init.trunc_normal_``, the result really has standard deviation ``std`` after truncation to ``[-2 std, 2 std]``.
That function is used under the MIT License of its repository, reproduced here:

    MIT License

    Copyright (c) 2025. Samsung Electronics Co., Ltd. All Rights Reserved.

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.
"""

from __future__ import annotations

import math

import torch
from torch import nn


def trunc_normal_init_(tensor: torch.Tensor, std: float = 1.0, lower: float = -2.0, upper: float = 2.0) -> torch.Tensor:
    """Fill ``tensor`` in place with a normal truncated to ``[lower, upper]`` standard deviations, of true std ``std``."""
    with torch.no_grad():
        if std == 0:
            return tensor.zero_()
        # 1. The CDF values of the truncation bounds, and the std correction for the truncated distribution.
        sqrt2 = math.sqrt(2)
        a, b = math.erf(lower / sqrt2), math.erf(upper / sqrt2)
        z = (b - a) / 2
        c = (2 * math.pi) ** -0.5
        pdf_u, pdf_l = c * math.exp(-0.5 * lower**2), c * math.exp(-0.5 * upper**2)
        comp_std = std / math.sqrt(1 - (upper * pdf_u - lower * pdf_l) / z - ((pdf_u - pdf_l) / z) ** 2)
        # 2. Inverse-CDF sampling: uniform in CDF space, then erfinv, then clip to the bounds.
        tensor.uniform_(a, b)
        tensor.erfinv_()
        tensor.mul_(sqrt2 * comp_std)
        tensor.clip_(lower * comp_std, upper * comp_std)
    return tensor


def init_trm_weights(root: nn.Module, embedding_std: float) -> None:
    """Every Linear: truncated LeCun normal (std ``1 / sqrt(fan_in)``), zero bias; every Embedding: std ``embedding_std``.

    This is the code's ``CastedLinear`` / ``CastedEmbedding`` initialisation. The halting head and the initial states
    are set afterwards by their owners (zero weight / bias -5, and std 1).
    """
    for module in root.modules():
        if isinstance(module, nn.Linear):
            trunc_normal_init_(module.weight, std=1.0 / math.sqrt(module.in_features))
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            trunc_normal_init_(module.weight, std=embedding_std)
