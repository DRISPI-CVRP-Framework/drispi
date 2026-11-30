"""Synthetic bandit harness and log replay."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from drispi.haos import logtables as lt
from drispi.haos import replay as rp
from drispi.haos import sim
from drispi.haos.rules import build_variant, default_wheels, v1_rule

ROOT = Path("data/results/lagrange_benchmark")


def _cell(label, scen, sigma=0.052, horizon=68, n=120, **kw):
    return sim.run_cell(
        lambda w: build_variant(label, w), sim.all_scenarios()[scen], sigma, horizon, n, **kw
    )


def test_scenarios_have_centered_effects_and_consistent_shapes() -> None:
    for sc in sim.all_scenarios().values():
        wheels = sc.wheels()
        for w, spec in wheels.items():
            assert len(sc.mu[w]) == spec.n_arms
            if sc.name.startswith(("S1", "S3")):
                assert sum(sc.mu[w]) == pytest.approx(0.0, abs=1e-12)
    s4 = sim.scenario_s4()
    assert s4.effects(sim.WARMUP, 68)["paradigm"][0] > 0  # vertex ahead early
    assert s4.effects(sim.WARMUP + 40, 68)["paradigm"][1] > 0  # route ahead later


def test_quality_bounds_ordering() -> None:
    uni, best = sim.quality_bounds(sim.scenario_s1())
    assert uni == pytest.approx(0.0, abs=0.07) and best > uni
    u0, b0 = sim.quality_bounds(sim.scenario_s0())
    assert u0 == b0 == 0.0


def test_cells_are_reproducible_and_share_noise_across_rules() -> None:
    a = _cell("v1", "S2", n=40).to_dict()
    b = _cell("v1", "S2", n=40).to_dict()
    assert a == b
    ns = [sim.make_noise(s, 30) for s in np.random.SeedSequence(5).spawn(2)]
    assert not np.array_equal(ns[0].eps, ns[1].eps)
    # noise depends on scenario and horizon only, not on the rule or sigma
    c = _cell("lin_base_add:eta=30", "S2", n=40)
    assert c.n == 40


def test_v1_in_s0_with_logged_histogram_rewards_is_near_uniform_like_thesis() -> None:
    c = _cell("v1", "S0", n=300, hist_mode=True)
    assert all(1.2 < r < 2.2 for r in c.top_ratio.values()), c.top_ratio
    assert all(0.1 < t < 0.4 for t in c.tv_seeds.values()), c.tv_seeds


def test_harness_detects_a_learner_and_not_a_null() -> None:
    learner = _cell("std_exp:eta=0.3", "S2", sigma=0.052, n=200)
    assert learner.lead_route is not None and learner.lead_route > 0.8
    null = _cell("std_exp:eta=0.3", "S0", n=200)
    # without an effect the concentration stays near the uniform level of a mild learner
    assert max(null.top_ratio.values()) < 2.0


def test_v1_does_not_separate_s2_arms_by_construction_of_its_reward() -> None:
    """The v1 reward bucket depends on the incumbent, so the paradigm signal is weak but defined."""
    c = _cell("v1", "S2", sigma=0.21, n=200)
    assert 0.3 < c.lead_route < 0.8


def test_summary_fields_are_complete() -> None:
    c = _cell("rank_base_add:scale=30", "S1", n=30).to_dict()
    for key in ("top_ratio", "tv_seeds", "spearman_med", "quality_gain", "clipped_share",
                "negative_share"):
        assert key in c
    assert set(c["top_ratio"]) == set(default_wheels(6))


# -- replay ---------------------------------------------------------------------------------


@pytest.mark.skipif(not ROOT.exists(), reason="thesis campaign data not available")
def test_replay_extracts_draws_and_reproduces_logged_snapshots() -> None:
    ref = next(r for r in lt.find_runs(ROOT) if r.instance == "X-n1048-k237" and r.seed == 11)
    run = rp.extract_run(ref)
    assert len(run.draws) > 50
    assert all((r["joint_check"] or 0.0) < 1e-6 for r in run.draws)
    # draw-time probabilities come from the previous iteration's snapshot
    row = next(r for r in run.draws if r["iteration"] == 11)
    assert row["joint_prob"] == pytest.approx(
        np.prod([row[f"p_{n}"] for n in ("k", "lambda", "paradigm", "method", "solver")])
    )
    # the v1 replay reproduces the logged weights until the first deferred credit
    res = rp.replay_rule(v1_rule(rp.wheel_specs_of(run)), run, track_probs=True,
                         stop_before_deferred=True)
    assert res.probs_by_iter
    for it, probs in res.probs_by_iter.items():
        for lv, name in lt.WHEEL_NAMES.items():
            logged = run.snapshots[it][lv]["probabilities"]
            assert probs[name] == pytest.approx(logged, abs=1e-12)


@pytest.mark.skipif(not ROOT.exists(), reason="thesis campaign data not available")
def test_stage_order_under_ct_removes_the_improvement_bucket() -> None:
    ref = next(r for r in lt.find_runs(ROOT) if r.instance == "X-n1048-k237" and r.seed == 11)
    rows = [r for r in rp.extract_run(ref).draws if not r["warmup"] and r["bg_cost"] is not None]
    v1 = np.array([r["v1_bg_reward"] for r in rows])
    ct = np.array([r["ct_bg_reward"] for r in rows])
    assert (v1 == 4).mean() > 0.6
    assert (ct == 4).mean() < 0.02  # the bucket needs a candidate between C_t and _last_cost


@pytest.mark.skipif(not ROOT.exists(), reason="thesis campaign data not available")
def test_replay_candidate_credits_have_the_expected_shape() -> None:
    ref = next(r for r in lt.find_runs(ROOT) if r.instance == "X-n1048-k237" and r.seed == 11)
    run = rp.extract_run(ref)
    res = rp.replay_rule(build_variant("lin_base_add:eta=30", rp.wheel_specs_of(run)), run)
    c = res.credits
    assert len(c["credit"]) == len(c["p"]) == len(c["wheel"]) > 100
    assert set(c["channel"]) == {"bg"}  # candidates score the BG candidate only
    stats = rp.pooled_credit_stats([res])
    assert 0.2 < stats["negative_credit_share"] < 0.8
    sp = rp.aq_spearman(run, res.final_probs)
    assert set(sp) == set(lt.WHEEL_NAMES.values())
