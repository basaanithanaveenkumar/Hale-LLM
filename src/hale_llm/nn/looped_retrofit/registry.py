"""Name -> window runner lookup (``model.retrofit_mode`` in YAML)."""

from __future__ import annotations

from collections.abc import Callable

from hale_llm.nn.looped_retrofit.window_runner import WindowRunner
from hale_llm.registry import NamedRegistry

WINDOW_RUNNERS = NamedRegistry("retrofit_mode")


def register_window_runner(name: str) -> Callable[[type[WindowRunner]], type[WindowRunner]]:
    """Class decorator: make a window runner selectable as ``model.retrofit_mode``."""

    def decorator(cls: type[WindowRunner]) -> type[WindowRunner]:
        cls.name = name
        WINDOW_RUNNERS.add(name, cls)
        return cls

    return decorator


def build_window_runner(mode: str, start: int, end: int, repeats: int, n_layers: int) -> WindowRunner:
    """Instantiate the runner registered as ``mode`` (KeyError lists the options)."""
    return WINDOW_RUNNERS.get(mode)(start, end, repeats, n_layers)
