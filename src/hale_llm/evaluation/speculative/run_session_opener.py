"""Load a run's checkpoint as an inference session, the way it was trained."""

from __future__ import annotations

import torch

import hale_llm.models  # noqa: F401  (registers the model variants)
from hale_llm.config.schema import RunConfig
from hale_llm.evaluation.speculative.run_checkpoint import RunCheckpoint
from hale_llm.inference import InferenceSession, load_session
from hale_llm.utils.device import get_device


class RunSessionOpener:
    """Rebuild the training config stored inside the checkpoint and load the model with it.

    The tokenizer is the one in ``<run>/tokenizer``, found next to ``checkpoints/`` by ``load_session``.
    """

    def __init__(self, device: str | None = None) -> None:
        self.device = get_device(device)

    def open(self, checkpoint: RunCheckpoint) -> InferenceSession:
        # mmap reads only the small config entry, not the multi-gigabyte weights.
        stored = torch.load(checkpoint.path, map_location="cpu", weights_only=False, mmap=True)
        cfg = RunConfig.model_validate(stored["config"])
        del stored
        cfg.device = self.device  # the run was trained on cuda; decode where this machine can
        cfg.sample.speculative = True
        return load_session(cfg, str(checkpoint.path), require_checkpoint=True)
