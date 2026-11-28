"""Fail-fast hardware check for one Transformer Engine recipe."""

from __future__ import annotations

from hale_llm.quantization.low_precision_unavailable_error import LowPrecisionUnavailableError
from hale_llm.quantization.transformer_engine.transformer_engine_api import TransformerEngineApi


class CapabilityCheck:
    """Ask TE itself whether a recipe's kernels run on the current GPU.

    TE ships one probe per format (``is_fp8_available``, ``is_mxfp8_available``, ...) that
    knows the exact compute-capability and CUDA / cuBLAS requirements, so we delegate to it
    instead of keeping our own copy of that table, which would drift with TE releases.
    """

    def __init__(self, probe: str, label: str, requirement: str) -> None:
        """``probe``: a ``transformer_engine.pytorch`` function name; ``requirement``: shown in errors."""
        self.probe = probe
        self.label = label
        self.requirement = requirement

    def check(self, device: str, api: TransformerEngineApi) -> None:
        """Raise :class:`LowPrecisionUnavailableError` unless ``label`` can run on ``device``."""
        # Step 1: TE kernels are CUDA-only; say so before an import that cannot work anyway.
        if not str(device).startswith("cuda"):
            raise LowPrecisionUnavailableError(
                f"{self.label} needs an NVIDIA GPU ({self.requirement}); the device is {device!r}. "
                "Use low_precision.recipe: none on this machine."
            )
        # Step 2: TE must import (raises the install hint otherwise).
        te = api.pytorch()
        # Step 3: let TE decide; return_reason=True gives (ok, why-not).
        probe = getattr(te, self.probe, None)
        if probe is None:
            raise LowPrecisionUnavailableError(
                f"this Transformer Engine has no {self.probe}(); upgrade to TE 2.x for {self.label}"
            )
        available, reason = probe(return_reason=True)
        if not available:
            raise LowPrecisionUnavailableError(
                f"{self.label} is unavailable here ({self.requirement}): {reason}"
            )
