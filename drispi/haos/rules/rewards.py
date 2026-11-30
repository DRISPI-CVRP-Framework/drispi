"""Outcome scoring: reference cost, scored candidate, reward form (C2, C6)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from .types import Outcome, RewardEvent

V1_IMMEDIATE = {"new_best": 10.0, "improvement": 4.0, "no_improvement": 1.0, "no_solution": 0.0}
V1_DEFERRED = {"new_best": 7.0, "improvement": 3.0, "no_improvement": 0.0, "no_solution": 0.0}


def pp(ref: float, cand: float) -> float:
    """Signed improvement of ``cand`` over ``ref`` in percentage points."""
    return 100.0 * (ref - cand) / ref


def v1_level(cost: float | None, best: float, last: float, table: dict[str, float]) -> float:
    if cost is None:
        return table["no_solution"]
    if cost < best:
        return table["new_best"]
    if cost < last:
        return table["improvement"]
    return table["no_improvement"]


class _Window:
    def __init__(self, size: int) -> None:
        self.size = size
        self.values: deque[float] = deque(maxlen=size)


class RewardForm:
    """Maps the outcome q (pp) of a candidate to a reward. Stateful for window forms."""

    name = "base"
    uses_q = True

    def value(self, q: float, key: str = "all") -> float:
        raise NotImplementedError


class Linear(RewardForm):
    name = "linear"

    def __init__(self, eta: float = 1.0) -> None:
        self.eta = eta

    def value(self, q: float, key: str = "all") -> float:
        return self.eta * q


class ClippedLinear(RewardForm):
    name = "clipped"

    def __init__(self, eta: float = 1.0, q_max: float = 1.0) -> None:
        self.eta, self.q_max = eta, q_max

    def value(self, q: float, key: str = "all") -> float:
        return self.eta * max(-self.q_max, min(self.q_max, q))


class WindowRank(RewardForm):
    """Share of the last ``W`` outcomes (including this one) that are <= q, in (0, 1]."""

    name = "rank"

    def __init__(self, window: int = 20) -> None:
        self.window = window
        self._w: dict[str, _Window] = {}

    def value(self, q: float, key: str = "all") -> float:
        w = self._w.setdefault(key, _Window(self.window))
        w.values.append(q)
        return sum(1 for v in w.values if v <= q) / len(w.values)


class Standardized(RewardForm):
    """(q - mean) / sd over a window that includes q. Zero until two points exist."""

    name = "standardized"

    def __init__(self, window: int = 20, min_sd: float = 1e-9) -> None:
        self.window = window
        self.min_sd = min_sd
        self._w: dict[str, _Window] = {}

    def value(self, q: float, key: str = "all") -> float:
        w = self._w.setdefault(key, _Window(self.window))
        w.values.append(q)
        n = len(w.values)
        if n < 2:
            return 0.0
        mu = sum(w.values) / n
        var = sum((v - mu) ** 2 for v in w.values) / (n - 1)
        sd = var**0.5
        return 0.0 if sd < self.min_sd else (q - mu) / sd


@dataclass
class OutcomeScorer:
    """Turns an :class:`Outcome` into reward events.

    ``form`` is a :class:`RewardForm`, or ``None`` for the v1 three-level
    reward (which uses the v1 references and ignores ``ref`` and ``scored``).

    ``ref``: ``incumbent_draw`` (C_t), ``dr_candidate`` (for the BG candidate,
    the DR candidate of the same draw), ``last_cost`` (v1 reference) or
    ``prev_final`` (final candidate of the previous iteration).
    ``scored``: ``bg``, ``dr``, ``best_of`` or ``both``.
    """

    form: RewardForm | None = None
    ref: str = "incumbent_draw"
    scored: str = "both"
    per_channel_window: bool = False
    v1_ref: str = "v1"  # three-level reward only: "v1" (best/last) or "ct" (last := C_t)

    def _ref_cost(self, o: Outcome, stage: str) -> float | None:
        if self.ref == "incumbent_draw":
            return o.ref_draw
        if self.ref == "dr_candidate":
            return o.dr_cost if stage == "bg" else o.ref_draw
        if self.ref == "last_cost":
            return o.last_at_dr if stage == "dr" else o.last_at_bg
        if self.ref == "prev_final":
            return o.prev_final if o.prev_final is not None else o.ref_draw
        raise ValueError(f"unknown reference: {self.ref!r}")

    def _score(self, o: Outcome, stage: str) -> RewardEvent | None:
        cand = o.dr_cost if stage == "dr" else o.bg_cost
        if cand is None:
            return None
        if self.form is None:
            best = o.best_at_dr if stage == "dr" else o.best_at_bg
            last = o.last_at_dr if stage == "dr" else o.last_at_bg
            if self.v1_ref == "ct":
                last = o.ref_draw
            return RewardEvent(stage, v1_level(cand, best, last, V1_IMMEDIATE))
        ref = self._ref_cost(o, stage)
        if ref is None or ref == float("inf") or ref <= 0:
            return None
        q = pp(ref, cand)
        key = stage if self.per_channel_window else "all"
        return RewardEvent(stage, self.form.value(q, key), q)

    def events(self, o: Outcome) -> list[RewardEvent]:
        if self.form is None:
            out = [self._score(o, "dr"), self._score(o, "bg")]
            return [e for e in out if e is not None]
        if self.scored == "bg":
            e = self._score(o, "bg")
            return [e] if e else []
        if self.scored == "dr":
            e = self._score(o, "dr")
            return [e] if e else []
        if self.scored == "both":
            return [e for e in (self._score(o, "dr"), self._score(o, "bg")) if e]
        if self.scored == "best_of":
            if o.bg_cost is not None and o.bg_cost <= o.dr_cost:
                e = self._score(o, "bg")
            else:
                e = self._score(o, "dr")
            return [e] if e else []
        raise ValueError(f"unknown scored candidate: {self.scored!r}")

    def deferred_from_q(self, q: float) -> float | None:
        """Reward of a deferred event with outcome ``q`` pp; ``None`` for the v1 table."""
        return None if self.form is None else self.form.value(q, "deferred")

    def deferred_value(self, o_ref: float, final_cost: float, best: float, last: float) -> float:
        """Reward of an SC/SP event (v1 table, or the form applied to its outcome)."""
        if self.form is None:
            return v1_level(final_cost, best, last, V1_DEFERRED)
        if not (o_ref > 0) or o_ref == float("inf"):
            return 0.0
        return self.form.value(pp(o_ref, final_cost), "deferred")
