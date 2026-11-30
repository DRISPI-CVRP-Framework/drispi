"""Controller modes for the configuration theta (HAOS v2 experiment interface).

Every mode implements the same draw: it returns a :class:`DrawRecord` that
carries the credited configuration, the applied configuration, the draw
probabilities the sampler used, and the coercion and clipping flags. The
feasibility adjustments (route paradigm without an incumbent, fleet clipping)
apply in every mode.

* ``haos``: roulette draw on the adaptive wheels, as in v1.
* ``random``: every wheel draws with probability ``1 / A``. The method is
  drawn uniformly from the wheel of the drawn paradigm (hierarchical
  uniformity).
* ``fixed``: theta_fix, resolved per instance. Five placeholder variates are
  drawn per iteration so the random stream stays aligned with the other modes.

The credit path is the same in all modes: the pipeline credits the underlying
``HAOS`` object. Under ``random`` and ``fixed`` that object is a *shadow*: it
receives every credit but never drives a draw (OQ-22).

The :class:`DrawRecord` registry is never consumed. Deferred credit can reach
any earlier iteration, so the draw-time data (HAOS v2 change C8) must persist
for the whole run.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, replace
from typing import Any

from drispi.core.instance import CVRPInstance
from drispi.haos.fixed import FixedResolution, FixedSpec, resolve_fixed
from drispi.haos.haos import HAOS, HAOSSelection
from drispi.haos.k_domain import parse_n_kmin

CONTROLLER_MODES = ("haos", "random", "fixed")

LEVELS = ("k", "lambda", "paradigm", "method", "solver")


def _finite_or_none(x: float | None) -> float | None:
    if x is None or not math.isfinite(x):
        return None
    return float(x)


@dataclass
class DrawRecord:
    """Everything the draw of one iteration knew when it was made."""

    iteration: int
    mode: str
    selection: HAOSSelection
    k_rolled: int
    k_applied: int
    coerced: bool
    clipped: bool
    draw_probs: dict[str, float]
    joint_prob: float
    incumbent_at_draw: float | None = None
    # Incumbent just before the decompose-route candidate is applied. Equals
    # ``dr_apply.incumbent_cost`` and is the C_t of the arm-quality analysis.
    ref_cost: float | None = None
    # True when theta_fix has a k outside the k domain (Fixed arm only).
    k_off_domain: bool = False

    def to_log_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "draw_probs": dict(self.draw_probs),
            "k_rolled": self.k_rolled,
            "k_applied": self.k_applied,
            "coerced": self.coerced,
            "clipped": self.clipped,
            "incumbent_at_draw": _finite_or_none(self.incumbent_at_draw),
            "k_off_domain": self.k_off_domain,
        }


def instance_n_K(instance: CVRPInstance) -> tuple[int, int]:
    """Customer count and the minimum fleet ``K`` (from the name, else derived)."""
    parsed = parse_n_kmin(instance.name)
    if parsed is not None:
        return instance.n_customers, parsed[1]
    total = sum(instance.demands[c] for c in instance.customers)
    return instance.n_customers, max(1, math.ceil(total / instance.capacity))


class Controller:
    """Base class: shared coercion, clipping, recording."""

    mode = "haos"

    def __init__(self, haos: HAOS) -> None:
        self.haos = haos
        self.records: dict[int, DrawRecord] = {}

    @property
    def shadow(self) -> bool:
        """True when the credits update a HAOS object that does not drive draws."""
        return self.mode != "haos"

    # -- mode-specific hooks ------------------------------------------------

    def _select(self, iteration: int, rng: random.Random) -> HAOSSelection:
        raise NotImplementedError

    def _coerce(
        self, selection: HAOSSelection, *, have_routes: bool, rng: random.Random
    ) -> HAOSSelection:
        raise NotImplementedError

    def _probs(self, selection: HAOSSelection) -> dict[str, float]:
        raise NotImplementedError

    # -- shared ---------------------------------------------------------------

    def draw(
        self,
        iteration: int,
        rng: random.Random,
        *,
        best_routes: list | None,
        incumbent_cost: float | None = None,
    ) -> DrawRecord:
        selection = self._select(iteration, rng)
        k_rolled = selection.k
        have_routes = best_routes is not None and len(best_routes) > 0
        coerced_sel = self._coerce(selection, have_routes=have_routes, rng=rng)
        coerced = coerced_sel.paradigm != selection.paradigm
        selection = coerced_sel
        clipped = False
        if selection.paradigm == "route" and best_routes is not None:
            capped = self.haos.cap_k_for_route_clustering(selection, len(best_routes))
            clipped = capped.k != selection.k
            selection = capped
        probs = self._probs(selection)
        joint = 1.0
        for v in probs.values():
            joint *= v
        record = DrawRecord(
            iteration=iteration,
            mode=self.mode,
            selection=selection,
            k_rolled=k_rolled,
            k_applied=selection.k,
            coerced=coerced,
            clipped=clipped,
            draw_probs=probs,
            joint_prob=joint,
            incumbent_at_draw=incumbent_cost,
            k_off_domain=getattr(self, "_k_off_domain", False),
        )
        self.records[iteration] = record
        return record

    def set_ref_cost(self, iteration: int, ref_cost: float) -> None:
        rec = self.records.get(iteration)
        if rec is not None:
            rec.ref_cost = float(ref_cost)

    def method_wheel(self, selection: HAOSSelection):
        h = self.haos
        return h.wheel_4a_vertex_method if selection.paradigm == "vertex" else h.wheel_4b_route_method


class HAOSController(Controller):
    """Adaptive roulette draw. Delegates to the v1 HAOS code unchanged."""

    mode = "haos"

    def _select(self, iteration: int, rng: random.Random) -> HAOSSelection:
        return self.haos.select(iteration, rng)

    def _coerce(
        self, selection: HAOSSelection, *, have_routes: bool, rng: random.Random
    ) -> HAOSSelection:
        return self.haos.coerce_vertex_when_no_routes(
            selection, best_solution_available=have_routes, rng=rng
        )

    def _probs(self, selection: HAOSSelection) -> dict[str, float]:
        h = self.haos
        return {
            "k": h.wheel_1_k.probabilities()[selection.k_index],
            "lambda": h.wheel_2_lambda.probabilities()[selection.lambda_index],
            "paradigm": h.wheel_3_paradigm.probabilities()[selection.paradigm_index],
            "method": self.method_wheel(selection).probabilities()[selection.method_index],
            "solver": h.wheel_5_solver.probabilities()[selection.solver_index],
        }


def _uniform_index(rng: random.Random, n: int) -> int:
    return rng.choices(range(n), weights=[1.0 / n] * n, k=1)[0]


class RandomController(Controller):
    """Uniform draw on every wheel; the method is uniform within the paradigm."""

    mode = "random"

    def _select(self, iteration: int, rng: random.Random) -> HAOSSelection:
        h = self.haos
        k_i = _uniform_index(rng, len(h.wheel_1_k.choices))
        l_i = _uniform_index(rng, len(h.wheel_2_lambda.choices))
        p_i = _uniform_index(rng, len(h.wheel_3_paradigm.choices))
        paradigm = h.wheel_3_paradigm.choices[p_i]
        mw = h.wheel_4a_vertex_method if paradigm == "vertex" else h.wheel_4b_route_method
        m_i = _uniform_index(rng, len(mw.choices))
        s_i = _uniform_index(rng, len(h.wheel_5_solver.choices))
        k = h.wheel_1_k.choices[k_i]
        return HAOSSelection(
            k=k,
            lambda_demand=h.wheel_2_lambda.choices[l_i],
            paradigm=paradigm,
            method=mw.choices[m_i],
            solver=h.wheel_5_solver.choices[s_i],
            k_index=k_i,
            lambda_index=l_i,
            paradigm_index=p_i,
            method_index=m_i,
            solver_index=s_i,
            k_rolled=k,
        )

    def _coerce(
        self, selection: HAOSSelection, *, have_routes: bool, rng: random.Random
    ) -> HAOSSelection:
        if selection.paradigm != "route" or have_routes:
            return selection
        h = self.haos
        vertex_index = h.wheel_3_paradigm.choices.index("vertex")
        m_i = _uniform_index(rng, len(h.wheel_4a_vertex_method.choices))
        return replace(
            selection,
            paradigm="vertex",
            method=h.wheel_4a_vertex_method.choices[m_i],
            paradigm_index=vertex_index,
            method_index=m_i,
        )

    def _probs(self, selection: HAOSSelection) -> dict[str, float]:
        h = self.haos
        return {
            "k": 1.0 / len(h.wheel_1_k.choices),
            "lambda": 1.0 / len(h.wheel_2_lambda.choices),
            "paradigm": 1.0 / len(h.wheel_3_paradigm.choices),
            "method": 1.0 / len(self.method_wheel(selection).choices),
            "solver": 1.0 / len(h.wheel_5_solver.choices),
        }


def _index_or_nearest(choices: list, value: Any) -> tuple[int, bool]:
    """Index of ``value``, else of the numerically nearest choice."""
    if value in choices:
        return choices.index(value), True
    best = min(range(len(choices)), key=lambda i: (abs(float(choices[i]) - float(value)), i))
    return best, False


class FixedController(Controller):
    """theta_fix. The shadow indices point at the nearest arm when off domain."""

    mode = "fixed"

    def __init__(self, haos: HAOS, instance: CVRPInstance, spec: FixedSpec) -> None:
        super().__init__(haos)
        n, K = instance_n_K(instance)
        self.resolution: FixedResolution = resolve_fixed(
            spec, list(haos.k_values), n_customers=n, K=K
        )
        r = self.resolution
        self._k_off_domain = not r.in_domain
        if r.paradigm not in haos.wheel_3_paradigm.choices:
            raise ValueError(f"fixed paradigm {r.paradigm!r} not in the paradigm domain")
        mw = haos.wheel_4a_vertex_method if r.paradigm == "vertex" else haos.wheel_4b_route_method
        if r.method not in mw.choices:
            raise ValueError(f"fixed method {r.method!r} not in the {r.paradigm} method domain")
        if r.fallback_vertex_method not in haos.wheel_4a_vertex_method.choices:
            raise ValueError(
                f"fixed fallback method {r.fallback_vertex_method!r} not in the vertex domain"
            )
        if r.solver not in haos.wheel_5_solver.choices:
            raise ValueError(f"fixed solver {r.solver!r} not in the solver domain")
        if r.lambda_demand not in haos.wheel_2_lambda.choices:
            raise ValueError(f"fixed lambda {r.lambda_demand!r} not in the lambda domain")

    def _select(self, iteration: int, rng: random.Random) -> HAOSSelection:
        for _ in LEVELS:  # placeholder variates keep the stream aligned
            rng.random()
        h, r = self.haos, self.resolution
        k_i, _ = _index_or_nearest(list(h.wheel_1_k.choices), r.k)
        l_i = h.wheel_2_lambda.choices.index(r.lambda_demand)
        p_i = h.wheel_3_paradigm.choices.index(r.paradigm)
        mw = h.wheel_4a_vertex_method if r.paradigm == "vertex" else h.wheel_4b_route_method
        return HAOSSelection(
            k=r.k,
            lambda_demand=r.lambda_demand,
            paradigm=r.paradigm,
            method=r.method,
            solver=r.solver,
            k_index=k_i,
            lambda_index=l_i,
            paradigm_index=p_i,
            method_index=mw.choices.index(r.method),
            solver_index=h.wheel_5_solver.choices.index(r.solver),
            k_rolled=r.k,
        )

    def _coerce(
        self, selection: HAOSSelection, *, have_routes: bool, rng: random.Random
    ) -> HAOSSelection:
        if selection.paradigm != "route" or have_routes:
            return selection
        rng.random()  # the HAOS redraw consumes one variate here
        h, r = self.haos, self.resolution
        return replace(
            selection,
            paradigm="vertex",
            method=r.fallback_vertex_method,
            paradigm_index=h.wheel_3_paradigm.choices.index("vertex"),
            method_index=h.wheel_4a_vertex_method.choices.index(r.fallback_vertex_method),
        )

    def _probs(self, selection: HAOSSelection) -> dict[str, float]:
        return dict.fromkeys(LEVELS, 1.0)


def build_controller(
    mode: str,
    haos: HAOS,
    instance: CVRPInstance,
    fixed_spec: FixedSpec | None = None,
) -> Controller:
    m = (mode or "haos").strip().lower()
    if m == "haos":
        return HAOSController(haos)
    if m == "random":
        return RandomController(haos)
    if m == "fixed":
        return FixedController(haos, instance, fixed_spec or FixedSpec())
    raise ValueError(f"Invalid controller_mode: {mode!r}; expected one of {CONTROLLER_MODES}")
