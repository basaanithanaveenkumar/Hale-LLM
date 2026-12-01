"""The outcome of evaluating one run: its plain speed, its speculative modes, or why it could not be loaded."""

from __future__ import annotations

from dataclasses import dataclass, field

from hale_llm.evaluation.speculative.decode_summary import DecodeSummary
from hale_llm.evaluation.speculative.run_checkpoint import RunCheckpoint


@dataclass
class RunReport:
    checkpoint: RunCheckpoint
    mtp_depth: int = 0  # 0 = no MTP modules
    plain: DecodeSummary | None = None
    speculative: list[DecodeSummary] = field(default_factory=list)
    error: str | None = None  # set when the checkpoint could not be loaded or decoded

    def speedup(self, summary: DecodeSummary) -> float:
        """Tokens per second of ``summary`` relative to this run's own plain decoding."""
        if self.plain is None or not self.plain.tokens_per_second:
            return 0.0
        return summary.tokens_per_second / self.plain.tokens_per_second
