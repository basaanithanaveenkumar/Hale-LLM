"""What one decode of one prompt produced and cost."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class DecodeMeasurement:
    """Text, tokens, wall time and (for speculative decoding) the draft counters of one prompt."""

    text: str
    new_tokens: int
    seconds: float
    # Speculative decoding only: rounds after the first token, drafts guessed / kept, and per depth how often
    # the depth was reached and then kept.
    rounds: int = 0
    drafts_proposed: int = 0
    drafts_accepted: int = 0
    depth_reached: list[int] = field(default_factory=list)
    depth_accepted: list[int] = field(default_factory=list)
