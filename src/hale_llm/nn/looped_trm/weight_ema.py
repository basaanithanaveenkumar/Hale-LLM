"""Exponential moving average of a module's weights (the official ``models/ema.py: EMAHelper``)."""

from __future__ import annotations

import weakref

import torch
from torch import nn
from torch.optim.optimizer import register_optimizer_step_post_hook

# Every attached EMA that is still alive. ONE global optimizer hook (registered on the first attach) serves them all and
# is never removed: removing a hook from inside a hook call (or from a garbage-collection callback that can fire during
# one) mutates PyTorch's hook dict while it is being iterated. A WeakSet drops dead EMAs safely by itself.
_ATTACHED: "weakref.WeakSet[WeightEMA]" = weakref.WeakSet()
_hook_registered = False


def _after_optimizer_step(optimizer, *_args) -> None:
    """Fold the parameters ``optimizer`` just stepped into every attached EMA that tracks them."""
    stepped = {id(p) for group in optimizer.param_groups for p in group["params"]}
    for ema in list(_ATTACHED):
        tracked = ema._tracked() if ema._tracked is not None else None
        if tracked is not None:
            ema.update(tracked, only=stepped)


class WeightEMA(nn.Module):
    """Keeps ``shadow = mu * shadow + (1 - mu) * param`` for every trainable parameter of a tracked module.

    The shadows are persistent buffers, so they travel with the checkpoint (resume, chat and eval see the EMA weights).
    Buffer names cannot contain dots, so ``layers.0.attn.proj.weight`` is stored as ``layers__0__attn__proj__weight``.
    The tracked module is NOT a submodule (its parameters must not be counted twice); it is passed to every call.

    :meth:`attach` updates the average after every optimizer step without any trainer support, through PyTorch's global
    optimizer step hook (the official ``pretrain.py`` calls ``ema_helper.update`` after ``optimizer.step()``).
    """

    def __init__(self, module: nn.Module, rate: float = 0.999) -> None:
        super().__init__()
        if not 0.0 < rate < 1.0:
            raise ValueError(f"rate={rate} must be strictly between 0 and 1")
        self.rate = rate
        # The code registers right after building the model: the shadow starts as a copy of the initial weights.
        self._names = [name for name, p in module.named_parameters() if p.requires_grad]
        for name, param in module.named_parameters():
            if param.requires_grad:
                self.register_buffer(self._key(name), param.detach().clone())
        self._tracked: weakref.ref | None = None  # set by attach()

    @staticmethod
    def _key(name: str) -> str:
        return name.replace(".", "__")

    @torch.no_grad()
    def update(self, module: nn.Module, only: set[int] | None = None) -> None:
        """Fold the current weights of ``module`` into the average; ``only`` limits it to these parameter ids."""
        params = dict(module.named_parameters())
        for name in self._names:
            param = params[name]
            if only is not None and id(param) not in only:
                continue
            shadow = getattr(self, self._key(name))
            shadow.mul_(self.rate).add_(param.detach().to(shadow.dtype), alpha=1.0 - self.rate)

    def attach(self, module: nn.Module) -> None:
        """Update the average every time ANY ``torch.optim.Optimizer`` steps parameters of ``module``.

        Each optimizer updates only the parameters it holds, so an optimizer made of two inner ones (Muon + AdamW)
        still folds every parameter in exactly once per training step. Skipped fp16 steps never call ``step``, so they
        are not folded in. Only weak references are kept, so an attached EMA never keeps a model alive.
        """
        global _hook_registered
        self._tracked = weakref.ref(module)
        _ATTACHED.add(self)
        if not _hook_registered:
            register_optimizer_step_post_hook(_after_optimizer_step)
            _hook_registered = True

    def shadow_parameters(self) -> dict[str, torch.Tensor]:
        """``{parameter name: averaged tensor}`` for ``torch.func.functional_call``."""
        return {name: getattr(self, self._key(name)) for name in self._names}
