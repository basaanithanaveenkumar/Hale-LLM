"""torchao's NVFP4 training linear, made safe for any token count and for our checkpoints.

Imports torchao at module level, so only :class:`TorchaoNVFP4` imports this file, lazily,
after checking that torchao is installed.
"""

from __future__ import annotations

import torch
from torch import nn
from torchao.prototype.moe_training.nvfp4_training.nvfp4_training import NVFP4Linear

from hale_llm.quantization.torchao.row_padding import RowPadding

#: torchao's NVFP4 Triton kernels need M, K and N all multiples of 128 (a tiling rule; the
#: NVFP4 format itself scales blocks of 16).
NVFP4_GEMM_ALIGNMENT = 128

#: TorchTitan's fixed random-Hadamard sign vector (torchtitan/quantization/nvfp4/linear.py).
#: A fixed vector makes runs reproducible across restarts, so it need not be checkpointed.
HADAMARD_SIGN_VECTOR = (1, 1, 1, -1, 1, -1, -1, -1, -1, -1, -1, 1, -1, 1, -1, -1)


class PaddedNVFP4Linear(NVFP4Linear):
    """``NVFP4Linear`` with rows padded to 128 and its helper buffers kept out of the state dict.

    torchao registers two persistent buffers, ``_sr_seed`` (stochastic-rounding seed) and
    ``_rht_sign_vector``. Saving them would add keys a plain model cannot load, so both are made
    non-persistent: the seed is redrawn on resume and the sign vector is TorchTitan's constant.
    """

    _row_padding = RowPadding(NVFP4_GEMM_ALIGNMENT)
    _helper_buffers = ("_sr_seed", "_rht_sign_vector")

    @classmethod
    def wrap(cls, linear: nn.Linear) -> PaddedNVFP4Linear:
        """Wrap ``linear``'s own parameters (``from_linear`` reuses them, no copy)."""
        new = cls.from_linear(linear, rht_sign_vector=HADAMARD_SIGN_VECTOR)
        for name in cls._helper_buffers:
            new._non_persistent_buffers_set.add(name)  # keep state-dict keys == plain nn.Linear
        new.train(linear.training)
        return new

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``[..., in_features]`` to ``[..., out_features]`` with all three GEMMs in NVFP4."""
        # torchao casts to bf16 itself; it only needs M % 128 == 0, which the padding provides.
        return self._row_padding.run(x, super().forward)  # [..., N]
