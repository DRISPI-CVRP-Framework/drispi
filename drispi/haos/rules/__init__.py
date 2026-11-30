"""Credit-rule library for HAOS v2 candidates (spec section 4)."""

from .baselines import EMA, Baseline, NoBaseline, WindowMean
from .candidates import CANDIDATES, VARIANTS, build_candidate, build_variant
from .deferred import SHARE_RULES, tag_credits
from .rewards import (
    ClippedLinear,
    Linear,
    OutcomeScorer,
    RewardForm,
    Standardized,
    WindowRank,
)
from .rule import CreditRule, v1_rule
from .types import (
    LEVELS,
    WHEELS,
    CreditInput,
    DeferredEvent,
    Outcome,
    RewardEvent,
    Selection,
    TagShare,
    WheelCredit,
    WheelSpec,
    default_wheels,
)
from .weights import AdditiveFloor, Exponential, ValueEstimate, WeightRep, floored

__all__ = [
    "CANDIDATES", "EMA", "LEVELS", "SHARE_RULES", "WHEELS", "AdditiveFloor", "Baseline",
    "ClippedLinear", "CreditInput", "CreditRule", "DeferredEvent", "Exponential", "Linear",
    "NoBaseline", "Outcome", "OutcomeScorer", "RewardEvent", "RewardForm", "Selection",
    "Standardized", "TagShare", "ValueEstimate", "WeightRep", "WheelCredit", "WheelSpec",
    "WindowMean", "WindowRank", "build_candidate", "default_wheels", "floored", "tag_credits",
    "v1_rule",
]
