"""Find the best checkpoint of every ablation run under a folder such as ``data/cloud_runs``."""

from __future__ import annotations

import re
from pathlib import Path

from loguru import logger

from hale_llm.evaluation.speculative.run_checkpoint import RunCheckpoint

# The trainer names its kept checkpoints ``step0005500_loss_3.3079.pt``.
_LOSS_IN_NAME = re.compile(r"loss_(\d+(?:\.\d+)?)\.pt$")
_RUN_PREFIX = "ablation_"


class CheckpointFinder:
    """Walk ``<root>/**/ablation_<name>/checkpoints/best/*.pt`` and keep the lowest-loss file of each run."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def find(self, only: list[str] | None = None) -> list[RunCheckpoint]:
        """Best checkpoint per run, sorted by run name. ``only`` keeps just the named runs."""
        if not self.root.is_dir():
            raise FileNotFoundError(f"runs folder not found: {self.root}")
        best: dict[str, RunCheckpoint] = {}
        for path in sorted(self.root.glob(f"**/{_RUN_PREFIX}*/checkpoints/best/*.pt")):
            match = _LOSS_IN_NAME.search(path.name)
            if match is None:
                logger.warning("skipping {}: no loss in the file name", path)
                continue
            # path = <run>/checkpoints/best/<file>, so the run folder is three levels up.
            name = path.parents[2].name.removeprefix(_RUN_PREFIX)
            candidate = RunCheckpoint(name=name, path=path, loss=float(match.group(1)))
            if only and name not in only:
                continue
            if name not in best or candidate.loss < best[name].loss:
                best[name] = candidate
        return [best[name] for name in sorted(best)]
