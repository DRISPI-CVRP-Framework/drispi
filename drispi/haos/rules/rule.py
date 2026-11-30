"""A credit rule: reward scoring, baseline, importance weighting, weight update."""

from __future__ import annotations

import random
from collections import deque

import numpy as np

from .baselines import Baseline, NoBaseline
from .deferred import tag_credits
from .rewards import OutcomeScorer
from .types import (
    LEVELS,
    CreditInput,
    DeferredEvent,
    Outcome,
    RewardEvent,
    Selection,
    WheelCredit,
    WheelSpec,
)
from .weights import AdditiveFloor, WeightRep

_LEVEL_OF_WHEEL = {
    "k": "k",
    "lambda": "lambda",
    "paradigm": "paradigm",
    "vertex_method": "method",
    "route_method": "method",
    "solver": "solver",
}


class CreditRule:
    """Composition of the options of spec section 4.

    ``importance``: ``none`` (v1), ``draw`` (credit ``r~ / p`` with the draw-time
    probability, C4 a) or ``clip`` (``min(1/p, rho_max)``, C4 c).
    ``method_p``: ``conditional`` uses ``p(m | paradigm)``, ``marginal`` uses
    ``p(paradigm) p(m | paradigm)`` (C4 d).
    ``assignment``: ``full`` credits every arm of the configuration with the
    same reward (v1). ``advantage`` credits each arm with the reward minus the
    effect of the other four arms, fitted by a ridge regression of the reward
    on one-hot arms over the last ``adv_window`` draws (C5, additive-regression
    remedy). The fit replaces the baseline once ``adv_min`` draws exist.
    """

    def __init__(
        self,
        name: str,
        wheels: dict[str, WheelSpec],
        scorer: OutcomeScorer,
        rep: WeightRep,
        baseline: Baseline | None = None,
        importance: str = "none",
        rho_max: float | None = None,
        method_p: str = "conditional",
        deferred: str = "broadcast",
        kappa: float = 1.0,
        warmup: int = 10,
        assignment: str = "full",
        adv_window: int = 60,
        adv_ridge: float = 1.0,
        adv_min: int = 10,
    ) -> None:
        if assignment not in ("full", "advantage"):
            raise ValueError("assignment must be 'full' or 'advantage'")
        if importance not in ("none", "draw", "clip"):
            raise ValueError("importance must be none, draw or clip")
        if importance == "clip" and rho_max is None:
            raise ValueError("importance='clip' needs rho_max")
        self.name = name
        self.wheels = wheels
        self.scorer = scorer
        self.rep = rep
        self.baseline = baseline or NoBaseline()
        self.importance = importance
        self.rho_max = rho_max
        self.method_p = method_p
        self.deferred = deferred
        self.kappa = kappa
        self.warmup = warmup
        self.assignment = assignment
        self.adv_ridge = adv_ridge
        self.adv_min = adv_min
        self._adv_hist: deque[tuple[tuple[int, ...], float]] = deque(maxlen=adv_window)
        self._adv_offset: dict[str, int] = {}
        off = 0
        for name, spec in wheels.items():
            self._adv_offset[name] = off
            off += spec.n_arms
        self._adv_dim = off

    # -- sampling -------------------------------------------------------------

    def probabilities(self, wheel: str) -> list[float]:
        return self.rep.probabilities(wheel)

    def draw(self, rng: random.Random) -> tuple[Selection, dict[str, float]]:
        """Hierarchical roulette draw in the v1 order; returns the draw probabilities."""
        p: dict[str, float] = {}
        idx: dict[str, int] = {}
        for wheel in ("k", "lambda", "paradigm"):
            probs = self.rep.probabilities(wheel)
            i = rng.choices(range(len(probs)), weights=probs, k=1)[0]
            idx[wheel] = i
            p[_LEVEL_OF_WHEEL[wheel]] = probs[i]
        mw = "vertex_method" if idx["paradigm"] == 0 else "route_method"
        probs = self.rep.probabilities(mw)
        m = rng.choices(range(len(probs)), weights=probs, k=1)[0]
        p["method"] = probs[m]
        probs = self.rep.probabilities("solver")
        s = rng.choices(range(len(probs)), weights=probs, k=1)[0]
        p["solver"] = probs[s]
        sel = Selection(idx["k"], idx["lambda"], idx["paradigm"], m, s)
        return sel, p

    # -- scoring and credit -----------------------------------------------------

    def score(self, outcome: Outcome) -> list[RewardEvent]:
        return self.scorer.events(outcome)

    def _p_for(self, wheel: str, p_draw: dict[str, float]) -> float:
        level = _LEVEL_OF_WHEEL[wheel]
        p = p_draw[level]
        if level == "method" and self.method_p == "marginal":
            p *= p_draw["paradigm"]
        return p

    def _advantage_fit(self) -> tuple[float, np.ndarray] | None:
        """Ridge fit of the reward on one-hot arms over the recent window."""
        n = len(self._adv_hist)
        if n < self.adv_min:
            return None
        dim = self._adv_dim
        x = np.zeros((n, dim + 1))
        y = np.empty(n)
        x[:, dim] = 1.0
        for i, (cols, val) in enumerate(self._adv_hist):
            x[i, list(cols)] = 1.0
            y[i] = val
        pen = np.eye(dim + 1) * self.adv_ridge
        pen[dim, dim] = 0.0  # the intercept is not shrunk
        beta = np.linalg.solve(x.T @ x + pen, x.T @ y)
        return float(beta[dim]), beta[:dim]

    def _columns(self, ci: CreditInput) -> dict[str, int]:
        return {w: self._adv_offset[w] + a for w, a in ci.selection.wheel_arms().items()}

    def credit(self, ci: CreditInput, *, observe: bool = True) -> list[WheelCredit]:
        """Credit one reward to the five arms of ``ci.selection``.

        ``observe`` feeds the draw to the advantage regression (immediate
        credits only; deferred credits are not observations of one draw).
        """
        if ci.iteration < self.warmup:
            return []
        cols = self._columns(ci)
        fit = self._advantage_fit() if self.assignment == "advantage" else None
        out: list[WheelCredit] = []
        for wheel, arm in ci.selection.wheel_arms().items():
            if fit is not None:
                c0, beta = fit
                others = sum(beta[c] for w, c in cols.items() if w != wheel)
                base = c0 + others
            else:
                b = self.baseline.value(wheel, ci.channel)
                base = ci.value if b is None else b
            r_tilde = ci.value - base
            p = self._p_for(wheel, ci.p_draw)
            if self.importance == "none":
                delta = r_tilde
            else:
                inv = 1.0 / p
                if self.importance == "clip":
                    inv = min(inv, self.rho_max)  # type: ignore[type-var]
                delta = r_tilde * inv
            before, after, clipped = self.rep.credit(wheel, arm, delta)
            self.baseline.update(wheel, ci.channel, ci.value)
            out.append(
                WheelCredit(wheel, arm, ci.value, base, p, delta, before, after, clipped)
            )
        if observe and self.assignment == "advantage":
            self._adv_hist.append((tuple(cols.values()), ci.value))
        return out

    def credit_deferred(
        self, event: DeferredEvent, p_draw_of: dict[int, dict[str, float]]
    ) -> list[WheelCredit]:
        """Credit an SC/SP event to its tags. ``p_draw_of`` maps draw iteration to probabilities."""
        if event.apply_iteration < self.warmup:
            return []
        out: list[WheelCredit] = []
        for tag, value in tag_credits(self.deferred, event, self.kappa):
            ci = CreditInput(
                # warm-up tags are credited if the apply iteration is past the warm-up
                iteration=max(tag.iteration, self.warmup),
                channel="deferred",
                selection=tag.selection,
                value=value,
                p_draw=p_draw_of.get(tag.iteration)
                or {lv: 1.0 / 2 for lv in LEVELS},
            )
            out.extend(self.credit(ci, observe=False))
        return out

    def end_iteration(self, iteration: int) -> None:
        """Global decay, suppressed during the warm-up (v1)."""
        if iteration >= self.warmup:
            self.rep.decay()


def v1_rule(wheels: dict[str, WheelSpec], *, w0: float = 10.0, gamma: float = 0.95,
            warmup: int = 10) -> CreditRule:
    """The thesis rule: three-level reward, additive floored weights, broadcast deferred."""
    return CreditRule(
        "v1", wheels, OutcomeScorer(form=None), AdditiveFloor(wheels, w0=w0, gamma=gamma),
        warmup=warmup,
    )
