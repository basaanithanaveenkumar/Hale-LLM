"""Time plain and self-speculative decoding of single prompts on a loaded model."""

from __future__ import annotations

import time

import torch

from hale_llm.evaluation.speculative.decode_measurement import DecodeMeasurement
from hale_llm.inference.encode import encode_prompt
from hale_llm.inference.session import InferenceSession
from hale_llm.inference.stop import cut_at_stop
from hale_llm.models.models_autoregressive.sample import sample_autoregressive
from hale_llm.models.models_mtp.speculative import SpeculativeDecoder


class DecodeBenchmark:
    """Run the same prompt with the plain sampler and with the model's own MTP depths as the draft model.

    Both paths recompute the whole window for every trunk pass (this code base has no KV cache), so the
    comparison is fair: the speedup comes only from needing fewer trunk passes per generated token.
    """

    def __init__(self, session: InferenceSession, max_new_tokens: int, temperature: float) -> None:
        self.session = session
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.eos_id = getattr(session.tokenizer, "eos_token_id", None)

    @property
    def max_draft_tokens(self) -> int:
        """How many drafts one round may guess (0 for a model without MTP modules)."""
        return self.session.model.cfg.model.mtp_depth if hasattr(self.session.model, "mtp") else 0

    def warm_up(self, prompt: str) -> None:
        """Untimed short runs, so kernel compilation and allocator growth do not land in the first timing."""
        self.plain(prompt, max_new_tokens=8)
        if self.max_draft_tokens:
            self.speculative(prompt, 1, max_new_tokens=8)

    def plain(self, prompt: str, max_new_tokens: int | None = None) -> DecodeMeasurement:
        """One trunk pass per generated token."""
        budget = max_new_tokens or self.max_new_tokens
        ids = encode_prompt(self.session.tokenizer, prompt, self.session.model, self.session.device)
        started = self._now()
        out = sample_autoregressive(self.session.model, self.session.tokenizer, ids, budget, self.temperature)
        seconds = self._now() - started
        return self._measurement(out, ids.size(1), seconds)

    def speculative(self, prompt: str, draft_tokens: int, max_new_tokens: int | None = None) -> DecodeMeasurement:
        """Guess ``draft_tokens`` tokens per round with the MTP depths, verify them with one trunk pass."""
        if self.max_draft_tokens == 0:
            raise ValueError("this model has no MTP modules to draft with")
        if not 1 <= draft_tokens <= self.max_draft_tokens:
            raise ValueError(f"draft_tokens={draft_tokens} must be between 1 and mtp_depth={self.max_draft_tokens}")
        budget = max_new_tokens or self.max_new_tokens
        model = self.session.model
        model.cfg.model.mtp_draft_tokens = draft_tokens  # the decoder reads it when it is built
        ids = encode_prompt(self.session.tokenizer, prompt, model, self.session.device)
        decoder = SpeculativeDecoder(model, self.session.tokenizer, self.temperature)
        started = self._now()
        out = decoder.generate(ids, budget)
        seconds = self._now() - started
        measurement = self._measurement(out, ids.size(1), seconds)
        measurement.rounds = decoder.rounds
        measurement.drafts_proposed = decoder.drafts_proposed
        measurement.drafts_accepted = decoder.drafts_accepted
        measurement.depth_reached = list(decoder.depth_reached)
        measurement.depth_accepted = list(decoder.depth_accepted)
        return measurement

    def _measurement(self, out: torch.Tensor, prompt_length: int, seconds: float) -> DecodeMeasurement:
        kept = cut_at_stop(out[0], prompt_length, self.eos_id)
        text = self.session.tokenizer.decode(kept[prompt_length:].tolist(), skip_special_tokens=True)
        return DecodeMeasurement(text=text, new_tokens=int(kept.numel() - prompt_length), seconds=seconds)

    def _now(self) -> float:
        """A clock reading taken after the device finished its queued work (GPU calls return early)."""
        device = self.session.device
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        elif device == "mps":
            torch.mps.synchronize()
        return time.perf_counter()
