"""Decide which layers of the hybrid model are parallel layers."""

from __future__ import annotations


class LayerPlan:
    """The 1-based numbers of the parallel layers among ``n_layers``; every other layer is a single block."""

    def __init__(self, n_layers: int, hybrid_cfg) -> None:
        self.n_layers = n_layers
        self.parallel = self._resolve(n_layers, hybrid_cfg)

    def is_parallel(self, number: int) -> bool:
        """Is layer ``number`` (counted from 1) a parallel layer?"""
        return number in self.parallel

    def describe(self) -> str:
        """One letter per layer, e.g. ``SSPSPSSS`` (P = parallel, S = single)."""
        return "".join("P" if self.is_parallel(i) else "S" for i in range(1, self.n_layers + 1))

    @staticmethod
    def _resolve(n_layers: int, cfg) -> frozenset[int]:
        # 1. An explicit list wins.
        if cfg.parallel_layers is not None:
            chosen = frozenset(cfg.parallel_layers)
            outside = sorted(i for i in chosen if not 1 <= i <= n_layers)
            if not chosen or outside:
                raise ValueError(f"hybrid.parallel_layers needs layer numbers in 1..{n_layers}, got {cfg.parallel_layers}")
            return chosen
        # 2. Otherwise: keep the edges single and pick the middle layers of the requested parity.
        edge = cfg.edge_layers if cfg.edge_layers is not None else max(1, n_layers // 4)
        middle = range(edge + 1, n_layers - edge + 1)
        wanted = {"odd": (1,), "even": (0,), "all": (0, 1)}[cfg.parity]
        chosen = frozenset(i for i in middle if i % 2 in wanted)
        if not chosen:
            raise ValueError(f"no {cfg.parity} middle layer in {n_layers} layers with edge_layers={edge}")
        return chosen
