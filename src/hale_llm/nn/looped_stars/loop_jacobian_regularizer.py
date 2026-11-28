"""The STARS Jacobian penalty of one loop step (Yang et al., arXiv 2605.26733; code github.com/njuyxw/STARS)."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel


class LoopJacobianRegularizer:
    """``||v^T J||^2`` for ``J = d step(h) / d h`` at a given state ``h``, with ``v`` from power iteration.

    STARS ("Jacobian Spectral Radius Regularization", Sec. 4.3 and Algorithm 1 of the paper) keeps a looped model's
    recurrence contractive by penalising how much one more loop step stretches its input. The official code
    (``train_addition/train.py``, ``LoopedTransformer.forward``) does, at the state after the LAST loop::

        x_end = x.detach().requires_grad_(True)
        v = randn_like(x_end); v = v / (||v|| + 1e-12)          # ONE norm over the whole [B, S, D] tensor
        for _ in range(spectral_iters):                          # 1 by default
            y = one_loop(x_end)
            v_j = grad(y, x_end, grad_outputs=v, create_graph=True, retain_graph=True)   # v^T J  (a VJP)
            v = v_j / (||v_j|| + 1e-12)
        reg_loss = ||v_j||^2

    This class does exactly that for any ``step(state) -> next_state``. Notes on the sources:

    * The paper writes a JVP ``J v`` and a per-sample mean; the code uses a VJP ``v^T J`` and one global norm (a
      JVP version is commented out). We follow the code. With one iteration and ``v`` uniform on the unit sphere,
      ``E[||v^T J||^2] = ||J||_F^2 / n`` (``n`` = number of entries of the state), a Hutchinson-style estimate of the
      mean squared singular value; with many iterations ``v <- v^T J / ||.||`` is power iteration on ``J^T`` and tends
      to ``rho(J)^2``, the squared spectral radius (largest |eigenvalue|) the paper names, when that eigenvalue is
      real and unique.
    * The state is detached, so the penalty trains only the parameters inside ``step`` (and, through
      ``create_graph=True``, it is differentiated twice).
    * The code rebuilds ``y = one_loop(x_end)`` in every iteration; here it is built once and reused
      (``retain_graph=True``), which gives the same numbers for one forward pass less per extra iteration.
    * ``force_math_attention`` is not in the paper/code; chosen here because the fused attention kernels (PyTorch's
      flash kernel on CPU, flash / memory-efficient on CUDA) have no double backward, while the math kernel has.
    """

    def __init__(self, power_iters: int = 1, eps: float = 1e-12, force_math_attention: bool = True) -> None:
        if power_iters < 1:
            raise ValueError(f"power_iters={power_iters} must be at least 1")
        self.power_iters = power_iters
        self.eps = eps
        self.force_math_attention = force_math_attention

    def __call__(self, step: Callable[[torch.Tensor], torch.Tensor], state: torch.Tensor) -> torch.Tensor:
        """The penalty, a scalar with a graph back to ``step``'s parameters. ``state`` is any shape, e.g. ``[B, S, D]``."""
        if not torch.is_grad_enabled():
            raise RuntimeError("the Jacobian penalty needs autograd: call it with gradients enabled")

        # 1. A fresh leaf at the given state: the penalty must not reach the loops that produced it.
        probe = state.detach().requires_grad_(True)  # [*state]

        # 2. One more loop step from there (math attention so that the graph can be differentiated twice).
        attention = sdpa_kernel(SDPBackend.MATH) if self.force_math_attention else nullcontext()
        with attention:
            stepped = step(probe)  # [*state]
        if stepped.shape != probe.shape:
            raise ValueError(f"step must keep the state's shape {tuple(probe.shape)}, got {tuple(stepped.shape)}")

        # 3. A random unit direction v ~ N(0, I) / ||.||, one norm over the whole tensor as in the official code.
        direction = torch.randn_like(probe)  # [*state]
        direction = direction / (direction.norm() + self.eps)

        # 4. Power iteration: v^T J, renormalised. The last product before renormalising is the penalty's vector.
        for _ in range(self.power_iters):
            pulled = torch.autograd.grad(
                stepped, probe, grad_outputs=direction, create_graph=True, retain_graph=True
            )[0]  # v^T J: [*state]
            direction = pulled / (pulled.norm() + self.eps)

        # 5. ||v^T J||^2 (in float32 so a bf16 state does not lose the small value).
        return pulled.float().pow(2).sum()  # scalar
