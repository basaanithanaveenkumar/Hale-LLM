"""Zero-pad a low-precision linear's token rows so every GEMM meets the kernel's shape rule."""

from __future__ import annotations

import functools

import torch
import torch.nn.functional as F
from loguru import logger
from torch import nn


class RowPaddedLinear:
    """Mixin placed in front of a low-precision linear class (see :func:`with_row_padding`).

    Transformer Engine's FP8 GEMMs need the input's flattened rows (the product of all dims but the
    last) to be a multiple of 8 (TE 2.x ``assert_dim_for_fp8_exec``; MXFP8 needs 32). The trunk sees
    ``B * S`` rows, but a routed MoE expert gets however many tokens picked it, and an MTP depth
    sees ``B * (S - k)``: any count, including odd ones. So the rows are padded with zeros up to
    ``row_multiple``, the linear runs, and the padding is sliced off again. This is exact:

    * a zero input row produces an output row that is cut away, so its output gradient is zero;
    * the weight gradient ``dY^T X`` and the bias gradient ``sum(dY)`` therefore get nothing from
      it;
    * zeros never raise an amax, so the FP8 scales are those of the real rows.

    An input with no rows at all (an expert nobody picked) skips the kernel and returns an empty
    result from ``F.linear``: there is no data to quantize, and an empty GEMM is not a supported
    kernel shape.
    """

    row_multiple: int = 16  # the converter sets the recipe's value on every instance

    def forward(self, inp: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        """``[..., in_features]`` in, ``[..., out_features]`` out, whatever the number of rows."""
        # Step 1: how many rows the kernel would see.
        features = inp.shape[-1]  # in_features
        rows = inp.numel() // features  # prod(inp.shape[:-1])

        # Step 2: no rows -> an empty output with the right shape and a (zero) gradient path to the
        # weight.
        if rows == 0:
            self._note_once(
                "_noted_empty", "{}: empty input, ran F.linear instead of the low-precision kernel"
            )
            # TE keeps an empty (non-Parameter) tensor as `bias` when bias=False.
            bias = self.bias if isinstance(self.bias, nn.Parameter) else None
            return F.linear(inp, self.weight, bias)  # [..., out_features], 0 rows

        # Step 3: already a multiple -> the kernel runs on the input as it is.
        remainder = rows % self.row_multiple
        if remainder == 0:
            return super().forward(inp, *args, **kwargs)  # [..., out_features]

        # Step 4: flatten, add zero rows up to the next multiple, run, cut the padding off, restore
        # the shape.
        self._note_once(
            "_noted_padding", "{}: padding token rows to a multiple of " + str(self.row_multiple)
        )
        flat = inp.reshape(rows, features)  # [rows, in]
        padding = flat.new_zeros(self.row_multiple - remainder, features)  # [pad, in]
        out = super().forward(torch.cat([flat, padding]), *args, **kwargs)  # [rows + pad, out]
        return out[:rows].reshape(*inp.shape[:-1], out.shape[-1])  # [..., out_features]

    def _note_once(self, flag: str, message: str) -> None:
        """Log ``message`` at debug level the first time this module takes that path."""
        if not getattr(self, flag, False):
            object.__setattr__(self, flag, True)
            logger.debug(message, type(self).__name__)


@functools.cache
def with_row_padding(linear_class: type[nn.Module]) -> type[nn.Module]:
    """``linear_class`` with :class:`RowPaddedLinear` in front of it (one class per base, cached).

    A subclass rather than a wrapper module keeps the parameter names ``<module>.weight`` and
    ``<module>.bias`` exactly as they were, which the optimizer's name-based grouping and the
    checkpoints rely on.
    """
    return type(
        f"RowPadded{linear_class.__name__}",
        (RowPaddedLinear, linear_class),
        {"__module__": __name__},
    )
