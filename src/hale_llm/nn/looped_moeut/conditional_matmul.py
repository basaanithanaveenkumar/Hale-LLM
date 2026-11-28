"""A pure-PyTorch stand-in for the ``cvmm`` Triton kernel of MoEUT / sigma-MoE: one matrix per row, picked by index.

The official code (github.com/robertcsordas/moeut, ``moeut/cvmm.py``) multiplies every selected (token, expert) pair
by that expert's matrix with a custom Triton kernel, which needs CUDA. This module does the same job with ordinary
PyTorch operations so that it runs on the CPU and on MPS, and autograd gives the backward pass for free:

    sort the pairs by expert  ->  one dense ``mm`` per expert that was picked at least once  ->  undo the sort

The result equals ``cvmm`` (without its optional ``reduction_weight``; the callers do that weighted sum themselves).
It is slower than the kernel on a GPU (a Python loop over the experts), which is the price of not depending on Triton.
"""

from __future__ import annotations

import torch


def conditional_matmul(
    inputs: torch.Tensor,
    expert_index: torch.Tensor,
    weight: torch.Tensor,
    row_index: torch.Tensor | None = None,
) -> torch.Tensor:
    """``out[i] = inputs[row_index[i]] @ weight[expert_index[i]]`` for every pair ``i``.

    Args:
        inputs: ``[N, d_in]`` rows (tokens, or token-head pairs).
        expert_index: ``[P]`` integer expert id of every pair, in ``0 .. E-1``.
        weight: ``[E, d_in, d_out]`` one matrix per expert.
        row_index: ``[P]`` which row of ``inputs`` each pair reads; ``None`` means pair ``i`` reads row ``i``
            (then ``P == N``).

    Returns:
        ``[P, d_out]``, in the order of the pairs.
    """
    n_experts, d_in, d_out = weight.shape
    if inputs.size(-1) != d_in:
        raise ValueError(f"inputs have {inputs.size(-1)} channels but every expert matrix expects {d_in}")
    if row_index is None and inputs.size(0) != expert_index.numel():
        raise ValueError(f"{inputs.size(0)} rows but {expert_index.numel()} expert ids and no row_index")

    # 1. Sort the pairs by expert so that each expert's pairs are one contiguous slice.
    order = torch.argsort(expert_index)  # [P]
    sorted_rows = order if row_index is None else row_index[order]  # [P] row of `inputs` read by each sorted pair
    gathered = inputs[sorted_rows]  # [P, d_in]
    # 2. How many pairs each expert got. ``tolist`` syncs with the device once per call; the loop needs Python ints.
    counts = torch.bincount(expert_index, minlength=n_experts).tolist()  # E ints

    # 3. One dense matrix product per expert that was picked, over its slice.
    pieces = []
    for expert, chunk in enumerate(torch.split(gathered, counts)):
        if chunk.numel() == 0:
            continue  # unused expert: nothing to compute (its weight simply gets no gradient this step)
        pieces.append(chunk @ weight[expert])  # [count, d_out]
    sorted_out = torch.cat(pieces) if pieces else gathered.new_zeros(0, d_out)  # [P, d_out]

    # 4. Put the results back in the order of the pairs: ``inverse`` undoes the sort.
    inverse = torch.empty_like(order)  # [P]
    inverse[order] = torch.arange(order.numel(), device=order.device)
    return sorted_out[inverse]  # [P, d_out]
