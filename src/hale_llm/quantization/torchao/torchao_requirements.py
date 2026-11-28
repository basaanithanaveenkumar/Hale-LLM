"""Checks that torchao and a recent enough NVIDIA GPU are present, with actionable errors."""

from __future__ import annotations

import importlib
from types import ModuleType

import torch

from hale_llm.quantization.low_precision_unavailable_error import LowPrecisionUnavailableError

#: How to get torchao into this environment (the ``lowp`` extra in pyproject.toml).
INSTALL_HINT = "install it with `uv sync --extra lowp` (or `pip install 'torchao>=0.18'`)"


class TorchaoRequirements:
    """The two things every torchao recipe needs: the library, and a GPU new enough for its matmuls.

    Both checks raise :class:`LowPrecisionUnavailableError`, which the trainer reports before
    any data is loaded, instead of a cryptic kernel error on the first step.
    """

    @staticmethod
    def import_module(module_path: str, recipe: str) -> ModuleType:
        """Import ``module_path`` from torchao, or explain how to install a torchao that has it.

        Every torchao import in this package goes through here, so the package itself imports
        on a machine without torchao (a Mac, or a CI box).
        """
        try:
            return importlib.import_module(module_path)
        except ImportError as error:
            raise LowPrecisionUnavailableError(
                f"low_precision.recipe={recipe} needs `{module_path}` from torchao, which could "
                f"not be imported ({error}); {INSTALL_HINT}, or choose recipe: none."
            ) from error

    @staticmethod
    def require_cuda_capability(
        device: str, minimum: tuple[int, int], recipe: str, gpus: str
    ) -> None:
        """Raise unless ``device`` is a CUDA GPU of compute capability ``minimum`` or newer.

        ``gpus`` names the GPUs that qualify (e.g. ``"H100, L40S, RTX 4090"``) for the message.
        """
        # Step 1: the scaled-matmul kernels exist only for CUDA; cpu and mps have none.
        if torch.device(device).type != "cuda":
            raise LowPrecisionUnavailableError(
                f"low_precision.recipe={recipe} runs only on an NVIDIA GPU with compute capability "
                f"{minimum[0]}.{minimum[1]}+ ({gpus}); the device is {device!r}. "
                "Use recipe: none here, or train on a CUDA machine."
            )
        # Step 2: a CUDA device string on a build or machine without a GPU.
        if not torch.cuda.is_available():
            raise LowPrecisionUnavailableError(
                f"low_precision.recipe={recipe} asked for {device!r} but CUDA is not available "
                "(no GPU visible, or a CPU-only PyTorch build)."
            )
        # Step 3: older GPUs have no FP8 / FP4 tensor cores, so the kernels would refuse to run.
        capability = torch.cuda.get_device_capability(torch.device(device))
        if capability < minimum:
            name = torch.cuda.get_device_name(torch.device(device))
            raise LowPrecisionUnavailableError(
                f"low_precision.recipe={recipe} needs compute capability "
                f"{minimum[0]}.{minimum[1]}+ ({gpus}); {name} is {capability[0]}.{capability[1]}. "
                "Pick a recipe for this GPU (torchao_fp8 needs 8.9+) or recipe: none."
            )
