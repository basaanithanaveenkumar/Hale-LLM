"""Which shared block runs at every depth of a Recursive Transformer (CYCLE or SEQUENCE parameter sharing)."""

from __future__ import annotations

SHARING_STRATEGIES = ("cycle", "sequence")


class SharingSchedule:
    """Maps every depth position ``l = 0 .. L-1`` (``L = K * B``) to ``(shared block, repetition)``.

    Bae et al., "Relaxed Recursive Transformers" (arXiv 2410.20672), Sec. 2.1 and Appendix B, with the index formulas
    of the first author's official code (``mixture_of_recursions/model/sharing_strategy/llama.py``)::

        CYCLE     block(l) = l mod K,   repetition(l) = l div K      0 1 .. K-1 | 0 1 .. K-1 | ...   (paper default)
        SEQUENCE  block(l) = l div B,   repetition(l) = l mod B      0 0 .. 0 | 1 1 .. 1 | ...       (B copies in a row)

    ``repetition`` is the index of the block's own LoRA module used at that depth: each block is run ``B`` times and
    has ``B`` LoRA modules, the first used at its first run, the second at its second, and so on (Sec. 2.3).
    """

    def __init__(self, n_shared: int, n_loops: int, strategy: str = "cycle") -> None:
        if n_shared < 1 or n_loops < 1:
            raise ValueError(f"need at least one shared block and one loop, got K={n_shared} B={n_loops}")
        if strategy not in SHARING_STRATEGIES:
            raise ValueError(f"strategy={strategy!r} must be one of {SHARING_STRATEGIES}")
        self.n_shared = n_shared
        self.n_loops = n_loops
        self.strategy = strategy
        depth = n_shared * n_loops
        if strategy == "cycle":
            self.positions = tuple((index % n_shared, index // n_shared) for index in range(depth))
        else:
            self.positions = tuple((index // n_loops, index % n_loops) for index in range(depth))

    @property
    def depth(self) -> int:
        """``L = K * B``: the number of blocks the residual stream passes through."""
        return len(self.positions)

    def depths_of_block(self, block_index: int) -> list[int]:
        """The depth positions that run ``block_index``, in repetition order (``[i, i + K, ..]`` for CYCLE)."""
        return [depth for depth, (block, _) in enumerate(self.positions) if block == block_index]
