"""Keep a Transformer Engine module's state-dict keys identical to the plain nn.Linear's."""

from __future__ import annotations

from typing import Any

from torch import nn

_EXTRA_STATE = "_extra_state"


class ExtraStateStripper:
    """Hide TE's ``_extra_state`` entry from ``state_dict`` and from strict loading.

    TE modules save their FP8 scaling metadata (amax history, scales) as ``_extra_state``.
    HALE-LLM checkpoints must load into a plain model for chat, so the entry is dropped on
    save, and a checkpoint without it (a plain one, or one saved through this converter)
    loads strictly. TE then starts from fresh scaling state, which delayed scaling
    re-estimates within a few steps and current / block scaling never needed.
    """

    def __init__(self) -> None:
        # Full keys the current load_state_dict call did not provide; cleared after each load.
        self._absent: set[str] = set()

    def install(self, module: nn.Module) -> None:
        """Register the save and load hooks on one TE module."""
        module.register_state_dict_post_hook(self._drop_on_save)
        module.register_load_state_dict_pre_hook(self._note_absent)
        module.register_load_state_dict_post_hook(self._forgive_absent)

    @staticmethod
    def _drop_on_save(
        module: nn.Module, state_dict: dict, prefix: str, local_metadata: Any
    ) -> None:
        state_dict.pop(prefix + _EXTRA_STATE, None)

    def _note_absent(
        self, module, state_dict, prefix, local_metadata, strict, missing, unexpected, errors
    ) -> None:
        # Only the pre hook sees this module's prefix, so remember the full key here.
        key = prefix + _EXTRA_STATE
        if key not in state_dict:
            self._absent.add(key)

    def _forgive_absent(self, module: nn.Module, incompatible_keys) -> None:
        # Editing missing_keys in place is PyTorch's documented way to relax strict loading.
        missing = incompatible_keys.missing_keys
        missing[:] = [key for key in missing if key not in self._absent]
        self._absent.clear()
