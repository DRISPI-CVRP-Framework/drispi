"""Controller modes: random uniformity, fixed fallback and clipping, stream alignment."""

from __future__ import annotations

import random
from collections import Counter

import pytest

from drispi.haos.config import HAOSConfig
from drispi.haos.controller import (
    CONTROLLER_MODES,
    FixedController,
    HAOSController,
    RandomController,
    build_controller,
)
from drispi.haos.fixed import FixedSpec, resolve_fixed_k
from drispi.haos.haos import HAOS
from tests.haos.test_haos import make_instance_20


def _haos() -> HAOS:
    return HAOS(
        config=HAOSConfig(k_min_routes_per_cluster=0, k_min_arm_spacing=1),
        instance=make_instance_20(),
    )


def _ctrl(mode: str, spec: FixedSpec | None = None):
    haos = _haos()
    return haos, build_controller(mode, haos, make_instance_20(), spec)


def test_build_controller_rejects_unknown_mode() -> None:
    with pytest.raises(ValueError, match="controller_mode"):
        build_controller("bandit", _haos(), make_instance_20())
    assert set(CONTROLLER_MODES) == {"haos", "random", "fixed"}


def test_shadow_flag() -> None:
    assert not _ctrl("haos")[1].shadow
    assert _ctrl("random")[1].shadow
    assert _ctrl("fixed")[1].shadow


def test_random_is_uniform_per_level_and_hierarchical_for_methods() -> None:
    haos, ctrl = _ctrl("random")
    assert isinstance(ctrl, RandomController)
    rng = random.Random(7)
    n = 6000
    recs = [ctrl.draw(i, rng, best_routes=["r1", "r2", "r3", "r4"]) for i in range(n)]
    ks = Counter(r.selection.k_rolled for r in recs)
    for k in haos.k_values:
        assert abs(ks[k] / n - 1 / len(haos.k_values)) < 0.03
    lam = Counter(r.selection.lambda_demand for r in recs)
    assert all(abs(lam[v] / n - 1 / 6) < 0.03 for v in haos.wheel_2_lambda.choices)
    par = Counter(r.selection.paradigm for r in recs)
    assert abs(par["vertex"] / n - 0.5) < 0.03
    for paradigm, wheel in (("vertex", haos.wheel_4a_vertex_method),
                            ("route", haos.wheel_4b_route_method)):
        sub = [r for r in recs if r.selection.paradigm == paradigm]
        cnt = Counter(r.selection.method for r in sub)
        for m in wheel.choices:
            assert abs(cnt[m] / len(sub) - 1 / len(wheel.choices)) < 0.04
    # the draw probability of the method is conditional on the paradigm
    r = next(r for r in recs if r.selection.paradigm == "route")
    assert r.draw_probs["method"] == pytest.approx(1 / 3)
    r = next(r for r in recs if r.selection.paradigm == "vertex")
    assert r.draw_probs["method"] == pytest.approx(1 / 5)


def test_random_coerces_route_without_incumbent_and_flags_it() -> None:
    _, ctrl = _ctrl("random")
    rng = random.Random(3)
    recs = [ctrl.draw(i, rng, best_routes=None) for i in range(300)]
    assert all(r.selection.paradigm == "vertex" for r in recs)
    assert any(r.coerced for r in recs)


def test_haos_controller_matches_haos_select() -> None:
    h1, ctrl = _ctrl("haos")
    h2 = _haos()
    assert isinstance(ctrl, HAOSController)
    r1, r2 = random.Random(5), random.Random(5)
    for i in range(30):
        rec = ctrl.draw(i, r1, best_routes=["a", "b", "c", "d"])
        sel = h2.select(i, r2)
        assert (rec.selection.lambda_demand, rec.selection.method, rec.selection.solver) == (
            sel.lambda_demand, sel.method, sel.solver,
        )
        assert rec.joint_prob == pytest.approx(
            h2.wheel_1_k.probabilities()[sel.k_index]
            * h2.wheel_2_lambda.probabilities()[sel.lambda_index]
            * h2.wheel_3_paradigm.probabilities()[sel.paradigm_index]
            * (h2.wheel_4a_vertex_method if sel.paradigm == "vertex"
               else h2.wheel_4b_route_method).probabilities()[sel.method_index]
            * h2.wheel_5_solver.probabilities()[sel.solver_index]
        )


def test_fixed_returns_theta_fix_with_unit_probability() -> None:
    spec = FixedSpec(k_rule="domain_quantile", k_param=1.0, lambda_demand=0.6, paradigm="vertex",
                     method="fcm", solver="ails2")
    _, ctrl = _ctrl("fixed", spec)
    assert isinstance(ctrl, FixedController)
    rng = random.Random(1)
    for i in range(5):
        rec = ctrl.draw(i, rng, best_routes=["a", "b", "c", "d"])
        s = rec.selection
        assert (s.k, s.lambda_demand, s.paradigm, s.method, s.solver) == (
            4, 0.6, "vertex", "fcm", "ails2")
        assert rec.joint_prob == 1.0
        assert rec.mode == "fixed"


def test_fixed_route_falls_back_to_vertex_method_without_incumbent() -> None:
    spec = FixedSpec(paradigm="route", method="kmeans", fallback_vertex_method="fcm")
    _, ctrl = _ctrl("fixed", spec)
    rec = ctrl.draw(0, random.Random(1), best_routes=None)
    assert rec.coerced
    assert rec.selection.paradigm == "vertex" and rec.selection.method == "fcm"
    rec = ctrl.draw(1, random.Random(1), best_routes=["a", "b", "c"])
    assert not rec.coerced and rec.selection.paradigm == "route"


def test_fixed_clips_k_to_route_count_and_keeps_rolled() -> None:
    spec = FixedSpec(k_rule="domain_quantile", k_param=1.0, paradigm="route")
    _, ctrl = _ctrl("fixed", spec)
    rec = ctrl.draw(3, random.Random(1), best_routes=["a", "b"])
    assert rec.clipped and rec.k_rolled == 4 and rec.k_applied == 2
    assert rec.to_log_dict()["clipped"] is True


def test_fixed_off_domain_k_is_flagged_and_snapping_is_explicit() -> None:
    from drispi.haos.fixed import resolve_fixed

    domain = [2, 4, 8]
    plain = resolve_fixed(
        FixedSpec(k_rule="customers_per_subcluster", k_param=4.0), domain, n_customers=20, K=8
    )
    assert plain.k == 5 and not plain.in_domain and not plain.snapped
    snapped = resolve_fixed(
        FixedSpec(k_rule="customers_per_subcluster", k_param=4.0, k_snap=True),
        domain, n_customers=20, K=8,
    )
    assert snapped.snapped and snapped.in_domain and snapped.k in (4, 8)
    assert snapped.k_unsnapped == 5


def test_fixed_rejects_values_outside_domains() -> None:
    for bad in (FixedSpec(solver="nope"), FixedSpec(lambda_demand=0.3),
                FixedSpec(paradigm="route", method="fcm"),
                FixedSpec(fallback_vertex_method="nope")):
        with pytest.raises(ValueError):
            _ctrl("fixed", bad)


@pytest.mark.parametrize("rule", ["bad", ""])
def test_fixed_k_rule_validation(rule: str) -> None:
    with pytest.raises(ValueError):
        resolve_fixed_k(FixedSpec(k_rule=rule), [2, 3, 4], n_customers=20, K=4)


def test_streams_stay_aligned_across_modes() -> None:
    """All modes consume the same number of variates per iteration with an incumbent."""
    consumed = {}
    for mode in ("haos", "random", "fixed"):
        _, ctrl = _ctrl(mode)
        rng = random.Random(11)
        for i in range(10):
            ctrl.draw(i, rng, best_routes=["a", "b", "c", "d"])
        consumed[mode] = rng.random()
    assert len(set(consumed.values())) == 1


class _CountingRandom(random.Random):
    calls = 0

    def random(self) -> float:  # noqa: D102
        self.calls += 1
        return super().random()


@pytest.mark.parametrize("mode", ["haos", "random", "fixed"])
def test_coercion_consumes_one_extra_variate(mode: str) -> None:
    """Five variates per draw (one per level); a coerced route draw takes one more."""
    spec = FixedSpec(paradigm="route") if mode == "fixed" else None
    _, ctrl = _ctrl(mode, spec)
    seen = set()
    for seed in range(40):
        rng = _CountingRandom(seed)
        rec = ctrl.draw(seed, rng, best_routes=None)
        seen.add((rec.coerced, rng.calls))
    assert (False, 5) in seen or mode == "fixed"
    assert (True, 6) in seen
    assert all(calls == 5 + int(coerced) for coerced, calls in seen)


def test_records_registry_is_never_consumed() -> None:
    _, ctrl = _ctrl("random")
    rng = random.Random(0)
    for i in range(40):
        ctrl.draw(i, rng, best_routes=["a", "b", "c"])
        ctrl.set_ref_cost(i, 100.0 - i)
    assert sorted(ctrl.records) == list(range(40))
    assert ctrl.records[7].ref_cost == pytest.approx(93.0)
