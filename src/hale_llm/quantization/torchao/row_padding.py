"""Pads the token rows of an activation to the multiple a block-scaled kernel needs."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F


class RowPadding:
    """Run a matmul on ``x`` with its token rows padded to a multiple of ``multiple``.

    Block-scaled kernels (MXFP8, NVFP4) also quantize the activation along the token axis for
    the weight gradient, so the number of rows must be a multiple of the block (32 for MXFP8,
    128 for the NVFP4 kernels). A routed MoE expert sees a different, arbitrary number of tokens
    every step, so TorchTitan pads the rows (``_pad_rows`` in its MXFP8Linear); this does the same.
    Zero rows add nothing to the weight gradient, and their outputs are dropped.
    """

    def __init__(self, multiple: int) -> None:
        if multiple <= 0:
            raise ValueError(f"row multiple must be positive, got {multiple}")
        self.multiple = multiple

    def run(self, x: torch.Tensor, matmul: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
        """Map ``x`` ``[..., K]`` to ``[..., N]`` via ``matmul``: ``[M_pad, K]`` -> ``[M_pad, N]``.

        ``M_pad`` is the token count ``M`` rounded up to a multiple of ``multiple``.
        """
        leading = x.shape[:-1]
        x_2d = x.reshape(-1, x.shape[-1])  # [M, K] every token is one row
        rows = x_2d.shape[0]
        missing = (-rows) % self.multiple  # rows to add so M_pad is a multiple of the block
        if missing:
            x_2d = F.pad(x_2d, (0, 0, 0, missing))  # [M_pad, K] zero rows at the end
        out_2d = matmul(x_2d)  # [M_pad, N]
        return out_2d[:rows].reshape(*leading, out_2d.shape[-1])  # [..., N] padding dropped
