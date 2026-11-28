"""torchao's MXFP8 linear, made safe for any token count and for bf16 autocast.

Imports torchao at module level, so only :class:`TorchaoMXFP8` imports this file, lazily,
after checking that torchao is installed.
"""

from __future__ import annotations

import torch
from torch import nn
from torchao.prototype.moe_training.mxfp8_linear import MXFP8Linear, _to_mxfp8_then_scaled_mm
from torchao.quantization.quantize_.common.kernel_preference import KernelPreference

from hale_llm.quantization.torchao.row_padding import RowPadding

#: MX block size: 32 consecutive values share one power-of-two (e8m0) scale.
MXFP8_BLOCK_SIZE = 32


class PaddedMXFP8Linear(MXFP8Linear):
    """``MXFP8Linear`` with TorchTitan's two fixes for training a real model.

    1. Rows are padded to a multiple of 32 (see :class:`RowPadding`), so a routed MoE expert,
       which gets an arbitrary number of tokens, works.
    2. Under autocast the input and weight are cast to the autocast dtype first. torchao's
       version multiplies them as they come, so a bf16 activation against the fp32 master
       weight fails; TorchTitan's MXFP8Linear likewise runs the GEMM in bf16.

    The parameters stay the original fp32 ``weight`` / ``bias``: the state dict is unchanged.
    """

    _row_padding = RowPadding(MXFP8_BLOCK_SIZE)

    @classmethod
    def from_linear(
        cls, linear: nn.Linear, kernel_preference: KernelPreference
    ) -> PaddedMXFP8Linear:
        """Wrap ``linear``'s own parameters (no copy, no re-initialisation)."""
        # Build on the meta device so no throwaway weight is allocated, then adopt the real ones.
        new = cls(
            linear.in_features,
            linear.out_features,
            bias=linear.bias is not None,
            device="meta",
            kernel_preference=kernel_preference,
        )
        new.weight = linear.weight
        new.bias = linear.bias
        new.train(linear.training)
        return new

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``[..., in_features]`` to ``[..., out_features]`` with all three GEMMs in MXFP8."""
        # Step 1: the GEMM dtype is autocast's (bf16) when it is on, else the weight's.
        device_type = x.device.type
        if torch.is_autocast_enabled(device_type):
            dtype = torch.get_autocast_dtype(device_type)
        else:
            dtype = self.weight.dtype
        weight = self.weight.to(dtype)  # [N, K] differentiable cast; the fp32 master gets the grad

        # Step 2: quantize to MXFP8 and multiply, with the rows padded to the MX block.
        def matmul(x_2d: torch.Tensor) -> torch.Tensor:
            return _to_mxfp8_then_scaled_mm(  # [M_pad, N]
                x_2d.to(dtype),
                weight,
                self.kernel_preference,
                self.scale_calculation_mode,
                self.wgrad_with_hp,
            )

        out = self._row_padding.run(x, matmul)  # [..., N]
        # Step 3: the bias is added in high precision, outside the quantized GEMM.
        if self.bias is not None:
            out = out + self.bias.to(out.dtype)  # [..., N]
        return out
