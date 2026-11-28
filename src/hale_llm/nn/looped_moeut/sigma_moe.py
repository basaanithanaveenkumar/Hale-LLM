"""sigma-MoE: the mixture-of-experts feed-forward of MoEUT (paper Sec. 2.1, Eqs. 1-3; official ``SigmaMoE``)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from hale_llm.nn.looped_moeut.conditional_matmul import conditional_matmul
from hale_llm.nn.looped_moeut.expert_selector import ExpertSelector
from hale_llm.nn.looped_moeut.initialisation import renorm_keep_std


class SigmaMoE(nn.Module):
    """``E`` small ReLU MLPs ("experts"); each token uses the ``k`` with the highest sigmoid score.

    For a token ``x`` (paper Eqs. 1-3)::

        s     = sigmoid(x_sel W_S)                         [E]   scores, NOT a softmax: experts do not compete
        top   = the k experts with the largest s
        y     = sum_{e in top} s[e] * ReLU(x W1[e]) W2[e]        W1[e]: [d, d_expert], W2[e]: [d_expert, d]

    ``x_sel`` is the input the scores are computed from. In MoEUT it is the layer-normed residual, while the experts
    themselves read the raw residual ``x`` (peri-layernorm, see :class:`MoEUTLayer`).

    Expert dropout (training only) removes each expert from the selection with probability ``expert_dropout`` before
    the top-k, as in the official code; the paper does not use it (default 0). The official ``SigmaMoE`` takes the
    weights of the chosen experts from the masked scores, which gives ``-inf`` if fewer than ``k`` experts survive the
    dropout; here they are read from the unmasked scores (as the official SwitchHead does), which is identical
    whenever ``k`` experts survive and stays finite otherwise.

    ``forward`` also returns the raw selection logits, from which the backbone computes the entropy balancing loss
    over every repetition of the layer (:func:`entropy_balancing_loss`).
    """

    needs_selection_input = True  # MoEUTLayer feeds it the layer-normed residual as the selection input

    def __init__(self, d_model: int, n_experts: int, expert_size: int, k: int, expert_dropout: float = 0.0) -> None:
        super().__init__()
        if not 1 <= k <= n_experts:
            raise ValueError(f"k={k} must be between 1 and n_experts={n_experts}")
        self.d_model = d_model
        self.n_experts = n_experts
        self.expert_size = expert_size
        self.k = k
        self.expert_dropout = expert_dropout
        # The official code's names: keys = W1 (up-projection), values = W2 (down-projection), expert_sel = W_S.
        self.keys = nn.Parameter(torch.empty(n_experts, d_model, expert_size))  # [E, d, d_expert]
        self.values = nn.Parameter(torch.empty(n_experts, expert_size, d_model))  # [E, d_expert, d]
        self.selector = ExpertSelector(d_model, n_experts)  # W_S: [E, d]
        # Share of the routing decisions each expert got in the last training call, [E] (1 / E each when even).
        # Same meaning as DeepseekMoE.expert_share; the trainer's logger plots it. A shared layer runs once per
        # repetition, so this is the share of its LAST repetition. Not in the paper/code; for monitoring only.
        self.expert_share: torch.Tensor | None = None

    @torch.no_grad()
    def reset_parameters(self, std_scale: float) -> None:
        """The official ``SigmaMoE.reset_parameters``; ``std_scale = sqrt(2 / n_layers)``."""
        weight = self.selector.expert_selection
        nn.init.normal_(weight, 0.0, std_scale / self.d_model**0.5)
        nn.init.normal_(self.keys, 0.0, std_scale / self.d_model**0.5)
        nn.init.normal_(self.values, 0.0, std_scale / (self.n_experts * self.expert_size) ** 0.5)
        renorm_keep_std(weight, dim=1)  # every expert's selection vector gets the same norm

    def select(self, selection_input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(logits [..., E], weights [..., k], experts [..., k])`` for ``selection_input`` ``[..., d]``."""
        logits = self.selector(selection_input)  # [..., E] raw scores, kept for the balancing loss
        scores = torch.sigmoid(logits)  # [..., E]
        ranked = scores
        if self.training and self.expert_dropout > 0:
            dropped = torch.rand_like(scores) < self.expert_dropout  # [..., E]
            ranked = scores.masked_fill(dropped, float("-inf"))
        experts = ranked.topk(self.k, dim=-1, sorted=False).indices  # [..., k]
        weights = torch.gather(scores, -1, experts)  # [..., k]
        return logits, weights, experts

    def forward(self, inputs: torch.Tensor, selection_input: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """``inputs`` ``[B, S, d]`` (and ``selection_input``, same shape) -> ``(output [B, S, d], logits [B, S, E])``."""
        B, S, d = inputs.shape
        # 1. Score the experts from the selection input and keep the top k of every token.
        logits, weights, experts = self.select(inputs if selection_input is None else selection_input)  # [B,S,E] [B,S,k] [B,S,k]
        if self.training:
            with torch.no_grad():  # how the N * k routing decisions were spread over the experts
                counts = torch.bincount(experts.reshape(-1), minlength=self.n_experts)  # [E]
                self.expert_share = (counts.float() / experts.numel()).detach()  # [E], sums to 1

        # 2. Every (token, chosen expert) pair: which token it reads and which expert it uses.
        flat_inputs = inputs.reshape(B * S, d)  # [N, d], N = B * S
        expert_ids = experts.reshape(-1)  # [N * k]
        token_ids = torch.arange(B * S, device=inputs.device).repeat_interleave(self.k)  # [N * k]

        # 3. Up-projection and ReLU of each pair with its expert's W1, then the down-projection with its W2.
        hidden = F.relu(conditional_matmul(flat_inputs, expert_ids, self.keys, token_ids))  # [N * k, d_expert]
        expert_out = conditional_matmul(hidden, expert_ids, self.values)  # [N * k, d]

        # 4. Weighted sum over the k experts of every token (the sigmoid scores are the weights).
        expert_out = expert_out.view(B, S, self.k, d)  # [B, S, k, d]
        output = (weights.unsqueeze(-1).to(expert_out.dtype) * expert_out).sum(dim=2)  # [B, S, d]
        return output, logits
