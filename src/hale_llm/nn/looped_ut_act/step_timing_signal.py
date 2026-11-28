"""The step ("vertical") timing signal the Universal Transformer adds at the start of every recurrent step."""

from __future__ import annotations

import torch
from torch import nn

from hale_llm.nn.looped_ut_act.timing_signal import timing_signal_1d

STEP_SIGNAL_TYPES = ("learned", "sinusoid", "none")


class StepTimingSignal(nn.Module):
    """A ``[d]`` vector telling the shared block which step ``t`` it is running.

    tensor2tensor ``add_step_timing_signal`` (``universal_transformer_util.py``) with ``step_timing_signal_type``:

    * ``"learned"`` (t2t default): ``get_layer_timing_signal_learned_1d``, a variable of shape
      ``[num_steps, 1, 1, d]`` initialised ``N(0, d^-0.5)`` and multiplied by ``sqrt(d)`` when read. We keep the same
      4-D shape and the same scale-on-read, so the optimizer sees the same parameter as in t2t. (A side effect we rely
      on: the parameter is not 2-D, so Muon does not treat it as a hidden matrix.)
    * ``"sinusoid"``: ``get_layer_timing_signal_sinusoid_1d``, row ``t`` of :func:`timing_signal_1d` over the steps.
      This is what the paper's Eq. 6-7 describe (the paper only mentions the sinusoid).
    * ``"none"``: t2t ``add_step_timing_signal = False``.
    """

    def __init__(self, d_model: int, num_steps: int, kind: str = "learned") -> None:
        super().__init__()
        if kind not in STEP_SIGNAL_TYPES:
            raise ValueError(f"step signal {kind!r} must be one of {STEP_SIGNAL_TYPES}")
        self.kind = kind
        self.d_model = d_model
        self.num_steps = num_steps
        if kind == "learned":
            self.layer_embedding = nn.Parameter(torch.randn(num_steps, 1, 1, d_model) * d_model**-0.5)
        elif kind == "sinusoid":
            self.register_buffer("table", timing_signal_1d(num_steps, d_model), persistent=False)

    def forward(self, step: int) -> torch.Tensor | None:
        """The signal of step ``step`` as ``[d]``, or None when no step signal is used."""
        if not 0 <= step < self.num_steps:
            raise IndexError(f"step {step} outside 0..{self.num_steps - 1}")
        if self.kind == "learned":
            return self.layer_embedding[step, 0, 0] * self.d_model**0.5  # [d]
        if self.kind == "sinusoid":
            return self.table[step]  # [d]
        return None
