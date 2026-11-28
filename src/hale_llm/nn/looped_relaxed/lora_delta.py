"""One LoRA delta per loop for a shared linear layer, added to its output by a forward hook."""

from __future__ import annotations

import torch
from torch import nn


class LoRADelta(nn.Module):
    """``B_b A_b x * scale`` for the active loop ``b``: the layer-wise relaxation of one shared matrix ``W'``.

    Relaxed Recursive Transformers (Bae et al., arXiv 2410.20672, Eq. 3) compute ``h = W' x + Delta W'_l x`` with
    ``Delta W'_l = B_l A_l``, ``A in R^{r x k}``, ``B in R^{d x r}``, and a separate pair per depth position ``l``. A shared
    matrix sits at ``n_loops`` depths, so it owns ``n_loops`` pairs; :attr:`active_loop` says which pair the next forward
    uses (the backbone sets it before running the block).

    * Rank: ``min(rank, in_features, out_features)``, as the official code caps it (``mixture_of_recursions``,
      ``model/relaxation/lora/config.py``).
    * Scale: ``alpha / rank`` (the peft convention the official code uses). The paper writes ``W' + BA`` with no scale,
      so ``alpha = None`` means ``alpha = rank`` (scale 1).
    * Init: the paper says "random Gaussian for matrix A and zero for B" (Appendix C) without a std. The
      Mixture-of-Recursions code uses peft's DEFAULT A init (kaiming-uniform), not a Gaussian. We follow the paper's
      Gaussian; the std ``1 / rank`` (peft's ``init_lora_weights="gaussian"``) is our choice, given in neither source.
    * Dropout on the LoRA input: peft's ``lora_dropout`` (not in the paper; default 0).

    The shared layer itself is not modified: :meth:`hook` is registered as a forward hook on it and adds the delta to its
    output. ``rows`` selects output rows of ``B``, so one full-width delta can serve several per-head projections.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        n_loops: int,
        alpha: float | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if rank < 1 or n_loops < 1:
            raise ValueError(f"LoRADelta needs rank >= 1 and n_loops >= 1, got rank={rank} n_loops={n_loops}")
        self.rank = min(rank, in_features, out_features)
        self.scale = (alpha if alpha is not None else self.rank) / self.rank
        self.lora_a = nn.ParameterList(nn.Parameter(torch.empty(self.rank, in_features)) for _ in range(n_loops))
        self.lora_b = nn.ParameterList(nn.Parameter(torch.empty(out_features, self.rank)) for _ in range(n_loops))
        self.dropout = nn.Dropout(dropout)
        self.active_loop = 0
        self.reset_parameters()

    @property
    def n_loops(self) -> int:
        return len(self.lora_a)

    def reset_parameters(self) -> None:
        """Standard LoRA init: ``A ~ N(0, 1 / r^2)``, ``B = 0``, so every delta starts at exactly zero."""
        for a, b in zip(self.lora_a, self.lora_b):
            nn.init.normal_(a, std=1.0 / self.rank)
            nn.init.zeros_(b)

    def weight_delta(self, loop: int) -> torch.Tensor:
        """``scale * B_loop A_loop`` as a dense ``[out, in]`` matrix (for tests and the SVD init)."""
        return self.scale * self.lora_b[loop] @ self.lora_a[loop]

    def forward(self, inputs: torch.Tensor, rows: slice | None = None) -> torch.Tensor:
        """``inputs`` ``[..., in]`` -> the delta ``[..., out]`` (or ``[..., len(rows)]``) of the active loop."""
        # 1. The active loop's pair; optionally only some output rows (one attention head's slice).
        a = self.lora_a[self.active_loop]  # [r, in]
        b = self.lora_b[self.active_loop]  # [out, r]
        if rows is not None:
            b = b[rows]  # [rows, r]
        # 2. Down to rank r, then back up, then the alpha / r scale.
        low_rank = self.dropout(inputs) @ a.t()  # [..., r]
        return (low_rank @ b.t()) * self.scale  # [..., out]

    def hook(self, module: nn.Module, args: tuple, output: torch.Tensor, rows: slice | None = None) -> torch.Tensor:
        """Forward hook for the shared layer: ``W' x (+ bias) + delta(x)``."""
        return output + self(args[0], rows)  # [..., out]
