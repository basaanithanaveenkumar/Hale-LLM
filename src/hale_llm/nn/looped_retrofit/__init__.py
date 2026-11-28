"""Training-free looping retrofit: re-run a window of a trained plain transformer's blocks at inference.

Importing this package registers the window runners ``block``, ``loop_parallel`` and ``middle_repeat``.
"""

from hale_llm.nn.looped_retrofit.block_repeat import BlockRepeat
from hale_llm.nn.looped_retrofit.loop_parallel import LoopParallel
from hale_llm.nn.looped_retrofit.middle_repeat import MiddleRepeat
from hale_llm.nn.looped_retrofit.registry import WINDOW_RUNNERS, build_window_runner, register_window_runner
from hale_llm.nn.looped_retrofit.retrofit_backbone import RetrofitLoopedBackbone
from hale_llm.nn.looped_retrofit.window_runner import WindowRunner

__all__ = [
    "WINDOW_RUNNERS",
    "BlockRepeat",
    "LoopParallel",
    "MiddleRepeat",
    "RetrofitLoopedBackbone",
    "WindowRunner",
    "build_window_runner",
    "register_window_runner",
]
