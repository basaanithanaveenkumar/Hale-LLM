"""Raised when an FP8 / FP4 recipe cannot run here."""


class LowPrecisionUnavailableError(RuntimeError):
    """The kernel library is missing or the GPU is too old for the chosen recipe."""
