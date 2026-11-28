"""Universal Transformer with Adaptive Computation Time (Dehghani et al. 2018): halting bookkeeping, timing signals, backbone."""

from hale_llm.nn.looped_ut_act.act_halting_tracker import ActHaltingTracker
from hale_llm.nn.looped_ut_act.halting_unit import HaltingUnit
from hale_llm.nn.looped_ut_act.step_timing_signal import StepTimingSignal
from hale_llm.nn.looped_ut_act.timing_signal import timing_signal_1d
from hale_llm.nn.looped_ut_act.ut_act_backbone import UniversalTransformerACTBackbone

__all__ = [
    "ActHaltingTracker",
    "HaltingUnit",
    "StepTimingSignal",
    "UniversalTransformerACTBackbone",
    "timing_signal_1d",
]
