"""Shared types of the credit-rule library (HAOS v2 candidates, spec section 4).

The rules are pure: they hold wheel state and map credit inputs to weight
updates. They know nothing about the pipeline, so the synthetic bandit test,
the log replay and (later) the pipeline can drive the same code.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# The five levels a configuration credits. The method level lives on one of
# two wheels, chosen by the paradigm of the configuration.
LEVELS = ("k", "lambda", "paradigm", "method", "solver")
WHEELS = ("k", "lambda", "paradigm", "vertex_method", "route_method", "solver")
PARADIGMS = ("vertex", "route")


@dataclass(frozen=True)
class WheelSpec:
    name: str
    n_arms: int
    min_weight: float  # nominal probability floor p_min


def default_wheels(k_arms: int = 7) -> dict[str, WheelSpec]:
    """Wheel sizes and probability floors of the deployed configuration (CF-04)."""
    return {
        "k": WheelSpec("k", k_arms, 0.025),
        "lambda": WheelSpec("lambda", 6, 0.05),
        "paradigm": WheelSpec("paradigm", 2, 0.10),
        "vertex_method": WheelSpec("vertex_method", 5, 0.05),
        "route_method": WheelSpec("route_method", 3, 0.05),
        "solver": WheelSpec("solver", 4, 0.05),
    }


@dataclass(frozen=True)
class Selection:
    """Arm indices of one configuration. ``method`` indexes the wheel of ``paradigm``."""

    k: int
    lambda_: int
    paradigm: int  # 0 vertex, 1 route
    method: int
    solver: int

    def wheel_arms(self) -> dict[str, int]:
        """Credited arm per wheel name (the method goes to its paradigm's wheel)."""
        method_wheel = "vertex_method" if self.paradigm == 0 else "route_method"
        return {
            "k": self.k,
            "lambda": self.lambda_,
            "paradigm": self.paradigm,
            method_wheel: self.method,
            "solver": self.solver,
        }

    def key(self) -> tuple[int, int, int, int, int]:
        return (self.k, self.lambda_, self.paradigm, self.method, self.solver)


@dataclass
class Outcome:
    """Costs of one iteration, as logged by the pipeline.

    ``best_at_*`` and ``last_at_*`` are the two v1 reference costs at the apply
    of each candidate: the live incumbent and the previously applied candidate.
    ``ref_draw`` is C_t, the incumbent at the draw, before the decompose-route
    candidate. ``bg_cost`` is None when no BG-AILS candidate came back.
    """

    iteration: int
    ref_draw: float
    dr_cost: float
    bg_cost: float | None
    best_at_dr: float
    last_at_dr: float
    best_at_bg: float | None = None
    last_at_bg: float | None = None
    prev_final: float | None = None


@dataclass
class RewardEvent:
    """One immediate reward to credit to the configuration of an iteration."""

    channel: str  # "dr" | "bg"
    value: float
    q: float | None = None  # outcome in percentage points, if defined


@dataclass
class TagShare:
    """One tag of a deferred (SC/SP) event."""

    selection: Selection
    iteration: int  # draw iteration of the tag
    n_routes: int = 1
    n_customers: int = 0
    pool_share: float | None = None


@dataclass
class DeferredEvent:
    apply_iteration: int
    value: float  # event reward (already scored by the reward form)
    tags: list[TagShare] = field(default_factory=list)


@dataclass
class CreditInput:
    """A credit to apply: reward value, the credited configuration and its draw data."""

    iteration: int  # draw iteration credited
    channel: str  # "dr" | "bg" | "deferred"
    selection: Selection
    value: float
    p_draw: dict[str, float]  # per level; method is conditional on the paradigm
    q: float | None = None


@dataclass
class WheelCredit:
    """What one credit did on one wheel (feeds the ``haos_credit`` event)."""

    wheel: str
    arm: int
    reward: float
    baseline: float
    p_draw: float
    credit: float
    weight_before: float
    weight_after: float
    clipped: bool
