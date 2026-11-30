"""Credit-rule library: v1 equivalence and the candidate pieces."""

from __future__ import annotations

import math
import random

import pytest

from drispi.haos.rules import (
    CANDIDATES,
    EMA,
    AdditiveFloor,
    CreditInput,
    DeferredEvent,
    Exponential,
    Linear,
    Outcome,
    OutcomeScorer,
    Selection,
    Standardized,
    TagShare,
    ValueEstimate,
    WindowMean,
    WindowRank,
    build_candidate,
    default_wheels,
    floored,
    tag_credits,
    v1_rule,
)
from drispi.haos.rules.candidates import VARIANTS, build_variant
from drispi.haos.rules.types import LEVELS
from drispi.haos.wheel import RouletteWheel

P = dict.fromkeys(LEVELS, 0.25)


def _sel(**kw) -> Selection:
    base = {"k": 1, "lambda_": 2, "paradigm": 0, "method": 1, "solver": 3}
    base.update(kw)
    return Selection(**base)


def test_v1_rule_equals_roulette_wheel_under_random_credits() -> None:
    wheels = default_wheels(7)
    rule = v1_rule(wheels)
    ref = {n: RouletteWheel(list(range(s.n_arms)), s.min_weight) for n, s in wheels.items()}
    rng = random.Random(0)
    for it in range(300):
        arms = {n: rng.randrange(s.n_arms) for n, s in wheels.items()}
        sel = Selection(arms["k"], arms["lambda"], 0, arms["vertex_method"], arms["solver"])
        value = float(rng.choice([10, 4, 1, 0, 7, 3]))
        rule.credit(CreditInput(it, "dr", sel, value, P))
        if it >= 10:  # warm-up: no credit and no decay
            for n, a in sel.wheel_arms().items():
                ref[n].update(a, value)
        rule.end_iteration(it)
        if it >= 10:
            for w in ref.values():
                w.decay_all(0.95)
        for n in wheels:
            assert rule.probabilities(n) == ref[n].probabilities(), (it, n)


def test_warmup_suppresses_credit_and_decay() -> None:
    rule = v1_rule(default_wheels(7), warmup=5)
    before = rule.rep.state()
    assert rule.credit(CreditInput(4, "dr", _sel(), 10.0, P)) == []
    rule.end_iteration(4)
    assert rule.rep.state() == before
    assert rule.credit(CreditInput(5, "dr", _sel(), 10.0, P))


def test_floored_probabilities_sum_to_one_and_respect_floor() -> None:
    p = floored([1000.0, 1.0, 1.0, 1.0], 0.1)
    assert sum(p) == pytest.approx(1.0) and min(p) > 0.0
    assert floored([0.0, 0.0], 0.05) == [0.5, 0.5]


def test_additive_floor_truncates_and_reports() -> None:
    rep = AdditiveFloor(default_wheels(7), w0=10.0, floor=5.0)
    before, after, clipped = rep.credit("solver", 0, -20.0)
    assert (before, after, clipped) == (10.0, 5.0, True)
    assert rep.credit("solver", 1, -2.0) == (10.0, 8.0, False)
    rep.decay()
    assert min(rep.weights("solver")) >= 5.0


def test_exponential_survives_large_credit() -> None:
    rep = Exponential(default_wheels(7), eta=5.0)
    rep.credit("k", 0, 1.0e4)
    probs = rep.probabilities("k")
    assert all(math.isfinite(p) for p in probs) and sum(probs) == pytest.approx(1.0)
    assert probs[0] == max(probs)


def test_value_estimate_moves_toward_reward_and_only_for_drawn_arm() -> None:
    rep = ValueEstimate(default_wheels(7), alpha=0.5, tau=1.0)
    rep.credit("paradigm", 1, 2.0)
    assert rep.state()["paradigm"] == [0.0, 1.0]
    assert rep.probabilities("paradigm")[1] > rep.probabilities("paradigm")[0]
    with pytest.raises(ValueError):
        ValueEstimate(default_wheels(7), mapping="argmax")


def test_baseline_removes_a_common_level() -> None:
    from drispi.haos.rules import CreditRule

    wheels = default_wheels(7)
    rule = CreditRule("t", wheels, OutcomeScorer(form=Linear(1.0)), AdditiveFloor(wheels, floor=0.0),
                      WindowMean(5), warmup=0)
    # first credit has no history: the reward is its own baseline, credit 0
    first = rule.credit(CreditInput(0, "bg", _sel(), 3.0, P))
    assert all(c.credit == 0.0 for c in first)
    second = rule.credit(CreditInput(1, "bg", _sel(), 5.0, P))
    assert all(c.credit == pytest.approx(2.0) for c in second)  # 5 - mean(3)


def test_ema_baseline_and_init() -> None:
    b = EMA(beta=0.5, init=1.0)
    assert b.value("k", "bg") == 1.0
    b.update("k", "bg", 3.0)
    b.update("k", "bg", 5.0)
    assert b.value("k", "bg") == pytest.approx(4.0)  # 0.5 * 3 + 0.5 * 5


def test_importance_weighting_divides_by_draw_probability_and_clips() -> None:
    from drispi.haos.rules import CreditRule

    wheels = default_wheels(7)

    def make(importance, rho=None):
        return CreditRule("t", wheels, OutcomeScorer(form=Linear(1.0)), Exponential(wheels, eta=0.1),
                          importance=importance, rho_max=rho, warmup=0)

    p = dict.fromkeys(LEVELS, 0.05)
    plain = make("none").credit(CreditInput(0, "bg", _sel(), 1.0, p))
    inv = make("draw").credit(CreditInput(0, "bg", _sel(), 1.0, p))
    clip = make("clip", 4.0).credit(CreditInput(0, "bg", _sel(), 1.0, p))
    assert plain[0].credit == 1.0
    assert inv[0].credit == pytest.approx(20.0)
    assert clip[0].credit == pytest.approx(4.0)
    with pytest.raises(ValueError):
        make("clip")
    marg = CreditRule("t", wheels, OutcomeScorer(form=Linear(1.0)), Exponential(wheels),
                      importance="draw", method_p="marginal", warmup=0)
    pm = {**p, "paradigm": 0.5, "method": 0.5}
    out = {c.wheel: c for c in marg.credit(CreditInput(0, "bg", _sel(), 1.0, pm))}
    assert out["vertex_method"].credit == pytest.approx(4.0)  # 1 / (0.5 * 0.5)


def test_window_forms() -> None:
    r = WindowRank(window=4)
    assert [r.value(x) for x in (1.0, 2.0, 0.0)] == pytest.approx([1.0, 1.0, 1 / 3])
    s = Standardized(window=10)
    assert s.value(1.0) == 0.0
    assert s.value(3.0) > 0.0


def _outcome(**kw) -> Outcome:
    base = dict(iteration=3, ref_draw=100.0, dr_cost=101.0, bg_cost=99.0, best_at_dr=100.0,
                last_at_dr=98.0, best_at_bg=100.0, last_at_bg=101.0, prev_final=98.0)
    base.update(kw)
    return Outcome(**base)


def test_v1_scorer_reproduces_stage_order_artifact() -> None:
    """BG is compared with ``_last_cost`` = the DR candidate: an improvement unless it set a new best."""
    ev = {e.channel: e.value for e in OutcomeScorer(form=None).events(_outcome())}
    assert ev == {"dr": 1.0, "bg": 10.0 if 99.0 < 100.0 else 4.0}
    worse = _outcome(bg_cost=100.5)
    ev = {e.channel: e.value for e in OutcomeScorer(form=None).events(worse)}
    assert ev["bg"] == 4.0  # 100.5 < last (101.0) although worse than C_t
    ct = OutcomeScorer(form=None, v1_ref="ct")
    assert {e.channel: e.value for e in ct.events(worse)}["bg"] == 1.0


@pytest.mark.parametrize("ref", ["incumbent_draw", "dr_candidate", "last_cost", "prev_final"])
def test_scorer_reference_options(ref: str) -> None:
    sc = OutcomeScorer(form=Linear(1.0), ref=ref, scored="bg")
    (e,) = sc.events(_outcome())
    expect = {"incumbent_draw": 100.0, "dr_candidate": 101.0, "last_cost": 101.0, "prev_final": 98.0}[ref]
    assert e.q == pytest.approx(100.0 * (expect - 99.0) / expect)


def test_scorer_scored_options_and_missing_bg() -> None:
    o = _outcome()
    assert [e.channel for e in OutcomeScorer(form=Linear(), scored="both").events(o)] == ["dr", "bg"]
    assert [e.channel for e in OutcomeScorer(form=Linear(), scored="best_of").events(o)] == ["bg"]
    no_bg = _outcome(bg_cost=None)
    assert [e.channel for e in OutcomeScorer(form=Linear(), scored="bg").events(no_bg)] == []
    assert [e.channel for e in OutcomeScorer(form=Linear(), scored="best_of").events(no_bg)] == ["dr"]
    with pytest.raises(ValueError):
        OutcomeScorer(form=Linear(), ref="nope").events(o)


def _event(values=(0, 1)) -> DeferredEvent:
    tags = [
        TagShare(_sel(k=i), iteration=10 + i, n_routes=n, n_customers=10 * n, pool_share=s)
        for i, (n, s) in enumerate(((1, 0.5), (3, 0.3), (6, 0.2)))
    ]
    return DeferredEvent(30, 6.0, tags)


def test_deferred_share_rules() -> None:
    ev = _event()
    assert [c for _, c in tag_credits("broadcast", ev)] == [6.0, 6.0, 6.0]
    route = [c for _, c in tag_credits("route_share", ev)]
    assert route == pytest.approx([0.6, 1.8, 3.6]) and sum(route) == pytest.approx(6.0)
    assert [c for _, c in tag_credits("literal", ev)] == pytest.approx([6.0, 2.0, 1.0])
    assert sum(c for _, c in tag_credits("customer_share", ev)) == pytest.approx(6.0)
    assert tag_credits("holdout", ev) == []
    expo = [c for _, c in tag_credits("exposure", ev)]
    # a tag is credited by how much its share of selected routes exceeds its pool share
    assert expo == pytest.approx([6 * (0.1 - 0.5), 6 * (0.3 - 0.3), 6 * (0.6 - 0.2)])
    with pytest.raises(ValueError):
        tag_credits("bogus", ev)


def test_credit_deferred_respects_warmup_and_uses_tag_probabilities() -> None:
    wheels = default_wheels(7)
    rule = build_candidate("v1", wheels, warmup=40)  # event applies at iteration 30
    assert rule.credit_deferred(_event(), {}) == []
    rule = build_candidate("v1", wheels, warmup=10)
    out = rule.credit_deferred(_event(), {})
    assert len(out) == 3 * 5  # three tags, five wheels each


def test_every_variant_builds_draws_and_credits() -> None:
    assert {v[1] for v in VARIANTS} <= set(CANDIDATES)
    rng = random.Random(1)
    for label, _, _ in VARIANTS:
        rule = build_variant(label, default_wheels(7))
        sel, p = rule.draw(rng)
        assert set(p) == set(LEVELS) and all(0 < v <= 1 for v in p.values())
        for it in range(14):
            out = _outcome(iteration=it)
            for e in rule.score(out):
                rule.credit(CreditInput(it, e.channel, sel, e.value, p, e.q))
            rule.end_iteration(it)
        for w in rule.wheels:
            probs = rule.probabilities(w)
            assert sum(probs) == pytest.approx(1.0) and all(math.isfinite(x) for x in probs)


def test_unknown_candidate_lists_known_names() -> None:
    with pytest.raises(ValueError, match="known"):
        build_candidate("nope", default_wheels(7))
