"""The measurements of one decoding mode over all prompts, reduced to the numbers we compare."""

from __future__ import annotations

from dataclasses import dataclass

from hale_llm.evaluation.speculative.decode_measurement import DecodeMeasurement


@dataclass
class DecodeSummary:
    """``label`` is ``plain`` or ``draft=K``. Rates are over every prompt pooled together."""

    label: str
    prompts: int
    new_tokens: int
    seconds: float
    tokens_per_second: float
    rounds: int
    drafts_proposed: int
    drafts_accepted: int
    acceptance_rate: float  # kept drafts / guessed drafts
    accepted_per_round: float  # kept drafts per verify pass: the extra tokens each trunk pass bought
    tokens_per_trunk_pass: float  # generated tokens / trunk passes (1 for plain decoding)
    acceptance_by_depth: list[float]  # share kept at each draft position, given the earlier ones were kept
    same_text_as_plain: int  # prompts whose text equals the plain decoder's (must be all of them when greedy)

    @classmethod
    def from_measurements(
        cls,
        label: str,
        measurements: list[DecodeMeasurement],
        plain_texts: list[str] | None = None,
    ) -> DecodeSummary:
        """Pool the prompts. ``plain_texts`` (same order) is what the exactness check compares against."""
        new_tokens = sum(m.new_tokens for m in measurements)
        seconds = sum(m.seconds for m in measurements)
        rounds = sum(m.rounds for m in measurements)
        proposed = sum(m.drafts_proposed for m in measurements)
        accepted = sum(m.drafts_accepted for m in measurements)
        # Trunk passes: one for the prompt plus one per round; plain decoding makes one pass per token.
        trunk_passes = new_tokens if rounds == 0 else len(measurements) + rounds
        depths = max((len(m.depth_reached) for m in measurements), default=0)
        by_depth = []
        for depth in range(depths):
            reached = sum(m.depth_reached[depth] for m in measurements if len(m.depth_reached) > depth)
            kept = sum(m.depth_accepted[depth] for m in measurements if len(m.depth_accepted) > depth)
            by_depth.append(kept / reached if reached else 0.0)
        same = (
            sum(m.text == text for m, text in zip(measurements, plain_texts))
            if plain_texts is not None
            else len(measurements)
        )
        return cls(
            label=label,
            prompts=len(measurements),
            new_tokens=new_tokens,
            seconds=seconds,
            tokens_per_second=new_tokens / seconds if seconds else 0.0,
            rounds=rounds,
            drafts_proposed=proposed,
            drafts_accepted=accepted,
            acceptance_rate=accepted / proposed if proposed else 0.0,
            accepted_per_round=accepted / rounds if rounds else 0.0,
            tokens_per_trunk_pass=new_tokens / trunk_passes if trunk_passes else 0.0,
            acceptance_by_depth=by_depth,
            same_text_as_plain=same,
        )
