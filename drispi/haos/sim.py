"""Synthetic bandit test for HAOS credit rules (spec section 8a).

A simulated run draws configurations from a rule's wheels and receives
outcomes generated from a known additive model

    q_t = mu0 + sum_l mu[l, a_l(theta_t)] + d (t - t_mid) + eps_t,   eps ~ N(0, sigma^2)

where ``q_t`` is the BG-AILS candidate quality against the incumbent C_t in
percentage points. Costs are built from ``q_t`` so that the v1 three-level
reward, which depends on the incumbent and on ``_last_cost`` in stage order,
emerges from the same model as the magnitude-based candidates. The noise,
repair gains and deferred-event randomness are pre-generated per replicate
and shared by all rules (common random numbers).

Assumptions that are not in the spec (flagged in the memo):

* ``mu0`` (the mean quality of a draw, -0.2473 pp, AQ) is added so that the
  incumbent-relative rewards are meaningful. It does not enter any contrast.
* Repair gain ``(dr - bg) / dr`` is log-normal with median 0.9 percent.
* A deferred event covers 1 to 5 tags. Its outcome carries the mean true
  effect of its tagged draws, so only rules that credit by contribution can
  profit from it. The v1 reward of an event is drawn from the logged
  histogram (7 / 3 / 0), independent of the arms.
"""

from __future__ import annotations

import math
import random
import zlib
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from drispi.haos.rules import (
    CreditInput,
    CreditRule,
    DeferredEvent,
    Outcome,
    Selection,
    TagShare,
    WheelSpec,
    default_wheels,
)

WARMUP = 10
DRIFT = -0.0032  # pp per iteration (AQ:63)
MU0 = -0.2473  # mean draw quality (AQ)
EVENT_RATE = 1.0 / 17.0
HORIZONS = (12, 68, 108)
SIGMAS = (0.037, 0.052, 0.10, 0.21)

# Logged immediate reward histogram per channel (data/results/haos_immediate_credits.csv).
HIST = {
    "dr": ((1.0, 4.0, 10.0), (16558, 3006, 239)),
    "bg": ((1.0, 4.0, 10.0), (3484, 15586, 103)),
}
DEFERRED_HIST = ((7.0, 3.0, 0.0), (649, 654, 42))

# Adjusted arm means of AQ (pp), by wheel. Order = wheel arm order of the pipeline.
AQ = {
    "k": [-0.1815, -0.2225, -0.2483, -0.2250, -0.2514, -0.1975],  # k = 2, 3, 4, 6, 8, 10
    "lambda": [-0.2468, -0.2660, -0.2790, -0.1867, -0.2373, -0.2720],
    "paradigm": [-0.3008, -0.1854],  # vertex, route
    "vertex_method": [-0.2568, -0.3351, -0.3284, -0.3511, -0.2277],
    "route_method": [-0.2050, -0.1781, -0.1860],
    "solver": [-0.2998, -0.2719, -0.2203, -0.1638],  # pyvrp, filo, filo2, ails2
}


def _center(v: list[float]) -> list[float]:
    m = sum(v) / len(v)
    return [x - m for x in v]


@dataclass
class Scenario:
    """True arm effects, possibly changing with the phase of the run."""

    name: str
    k_arms: int
    mu: dict[str, list[float]]  # phase 0 effects, centered per wheel
    mu_late: dict[str, list[float]] | None = None  # effects after ``switch`` (fraction of horizon)
    switch: float = 1.0 / 3.0
    note: str = ""

    def effects(self, t: int, horizon: int) -> dict[str, list[float]]:
        if self.mu_late is not None and t >= WARMUP + int(self.switch * horizon):
            return self.mu_late
        return self.mu

    def wheels(self) -> dict[str, WheelSpec]:
        return default_wheels(self.k_arms)


def _null(k_arms: int) -> dict[str, list[float]]:
    w = default_wheels(k_arms)
    return {n: [0.0] * s.n_arms for n, s in w.items()}


def scenario_s0(k_arms: int = 7) -> Scenario:
    return Scenario("S0", k_arms, _null(k_arms), note="all effects zero")


def scenario_s1(scale: float = 1.0) -> Scenario:
    mu = {n: [scale * x for x in _center(v)] for n, v in AQ.items()}
    name = "S1" if scale == 1.0 else f"S3x{scale:g}"
    return Scenario(name, len(AQ["k"]), mu, note=f"AQ adjusted means, spreads x{scale:g}")


def scenario_s2(delta: float = 0.1155, name: str = "S2") -> Scenario:
    mu = _null(7)
    mu["paradigm"] = [-delta / 2, delta / 2]
    return Scenario(name, 7, mu, note=f"paradigm only, route better by {delta} pp")


def scenario_s4() -> Scenario:
    early, late = _null(7), _null(7)
    early["paradigm"] = [0.0176 / 2, -0.0176 / 2]  # vertex ahead
    late["paradigm"] = [-0.1955 / 2, 0.1955 / 2]  # route ahead
    return Scenario("S4", 7, early, late, 1.0 / 3.0, "paradigm order flips after the first third")


def scenario_s5(n_arms: int, delta: float = 0.1155) -> Scenario:
    mu = _null(n_arms)
    mu["k"] = [delta * (n_arms - 1) / n_arms] + [-delta / n_arms] * (n_arms - 1)
    return Scenario(f"S5_k{n_arms}", n_arms, mu, note=f"best k arm ahead by {delta} pp of {n_arms}")


def all_scenarios() -> dict[str, Scenario]:
    out = [
        scenario_s0(), scenario_s1(), scenario_s2(), scenario_s2(0.0646, "S2lo"),
        scenario_s1(2.0), scenario_s1(4.0), scenario_s4(),
        scenario_s5(7), scenario_s5(8), scenario_s5(10),
    ]
    return {s.name: s for s in out}


# -- replicate noise (shared across rules) --------------------------------------------


@dataclass
class Noise:
    eps: np.ndarray  # (T,) standard normal
    gain_z: np.ndarray  # (T,) standard normal, log repair gain
    event: np.ndarray  # (T,) bool
    ev_u: np.ndarray  # (T, 16) uniforms for event structure
    ev_z: np.ndarray  # (T,) standard normal, event outcome noise
    hist: np.ndarray  # (T, 3) uniforms for histogram rewards (dr, bg, deferred)


def make_noise(seed_seq: np.random.SeedSequence, n_iter: int) -> Noise:
    g = np.random.default_rng(seed_seq)
    event = g.random(n_iter) < EVENT_RATE
    event[:WARMUP] = False
    return Noise(
        eps=g.standard_normal(n_iter), gain_z=g.standard_normal(n_iter), event=event,
        ev_u=g.random((n_iter, 16)), ev_z=g.standard_normal(n_iter), hist=g.random((n_iter, 3)),
    )


def _hist_draw(u: float, which) -> float:
    values, counts = which
    total = sum(counts)
    acc = 0.0
    for v, c in zip(values, counts, strict=True):
        acc += c / total
        if u < acc:
            return v
    return values[-1]


# -- one replicate ------------------------------------------------------------------------


@dataclass
class RunResult:
    final_probs: dict[str, list[float]]
    mean_true_quality: float  # post-warm-up draws, pp, centered effects only
    paradigm_route_prob: float
    credit_stats: dict[str, float] = field(default_factory=dict)


def true_quality(sel: Selection, mu: dict[str, list[float]]) -> float:
    return sum(mu[w][a] for w, a in sel.wheel_arms().items())


def run_replicate(
    rule: CreditRule,
    scenario: Scenario,
    sigma: float,
    horizon: int,
    noise: Noise,
    policy_seed: int,
    *,
    hist_mode: bool = False,
    deferred: bool = True,
) -> RunResult:
    """Simulate one run of ``horizon`` post-warm-up iterations.

    ``hist_mode`` draws the v1 immediate rewards from the logged histogram
    independently of the arms (harness calibration, spec 8a).
    """
    n_iter = WARMUP + horizon
    t_mid = WARMUP + horizon / 2.0
    rng = random.Random(policy_seed)
    best = 1.0e4  # incumbent cost C
    last = best  # v1 _last_cost
    pending_bg: list[CreditInput] = []
    sel_hist: list[Selection] = []
    p_hist: dict[int, dict[str, float]] = {}
    tq_sum, tq_n = 0.0, 0
    n_clipped = n_credits = 0
    neg = 0

    def credit(ci: CreditInput) -> None:
        nonlocal n_clipped, n_credits, neg
        for wc in rule.credit(ci):
            n_credits += 1
            n_clipped += wc.clipped
            neg += wc.credit < 0

    for t in range(n_iter):
        mu = scenario.effects(t, horizon)
        sel, p = rule.draw(rng)
        sel_hist.append(sel)
        p_hist[t] = p
        tq = true_quality(sel, mu)
        if t >= WARMUP:
            tq_sum += tq
            tq_n += 1
        q_bg = MU0 + tq + DRIFT * (t - t_mid) + sigma * noise.eps[t]
        gain = 0.009 * math.exp(1.0 * noise.gain_z[t])  # repair gain, fraction
        bg_cost = best * (1.0 - q_bg / 100.0)
        dr_cost = bg_cost * (1.0 + gain)
        out = Outcome(
            iteration=t, ref_draw=best, dr_cost=dr_cost, bg_cost=bg_cost,
            best_at_dr=best, last_at_dr=last, best_at_bg=min(best, dr_cost), last_at_bg=dr_cost,
            prev_final=last,
        )
        if hist_mode:
            events = rule.score(out)
            for e in events:
                e.value = _hist_draw(noise.hist[t, 0 if e.channel == "dr" else 1], HIST[e.channel])
        else:
            events = rule.score(out)
        best = min(best, dr_cost, bg_cost)
        last = bg_cost
        # v1 order inside iteration t: draw, drain the BG result of t-1 (credit, no decay),
        # DR credit of t, deferred credits, one decay.
        for ci in pending_bg:
            credit(ci)
        pending_bg = []
        for e in events:
            if e.channel == "dr":
                credit(CreditInput(t, "dr", sel, e.value, p, e.q))
        bg_events = [e for e in events if e.channel == "bg"]
        # deferred event at the end of the iteration (before the decay), as in v1
        if deferred and noise.event[t]:
            ev = _make_event(rule, scenario, sel_hist, p_hist, noise, t, sigma, horizon, hist_mode)
            if ev is not None:
                for wc in rule.credit_deferred(ev, p_hist):
                    n_credits += 1
                    n_clipped += wc.clipped
                    neg += wc.credit < 0
        rule.end_iteration(t)
        # The BG candidate of this draw is drained in the next iteration, after that draw
        pending_bg = [CreditInput(t, "bg", sel, e.value, p, e.q) for e in bg_events]
    for ci in pending_bg:
        credit(ci)
    probs = {w: list(rule.probabilities(w)) for w in rule.wheels}
    route_p = probs["paradigm"][1]
    return RunResult(
        probs, tq_sum / max(tq_n, 1), route_p,
        {"credits": n_credits, "clipped": n_clipped, "negative": neg},
    )


def _make_event(
    rule: CreditRule,
    scenario: Scenario,
    sel_hist: list[Selection],
    p_hist: dict[int, dict[str, float]],
    noise: Noise,
    t: int,
    sigma: float,
    horizon: int,
    hist_mode: bool,
) -> DeferredEvent | None:
    u = noise.ev_u[t]
    m = 1 + int(u[0] * 5)
    seen: set[int] = set()
    tags: list[TagShare] = []
    pool_total = 0
    qc: list[float] = []
    sizes: list[int] = []
    for i in range(m):
        it = int(u[1 + i] * (t + 1))
        if it in seen:
            continue
        seen.add(it)
        sizes.append(1 + int(u[6 + i] * 12))
        qc.append(true_quality(sel_hist[it], scenario.effects(it, horizon)))
        tags.append(TagShare(sel_hist[it], it))
    pool_total = sum(sizes)
    for tag, s, q in zip(tags, sizes, qc, strict=True):
        phi = 1.0 / (1.0 + math.exp(-(math.log(0.3 / 0.7) + 10.0 * q)))
        tag.n_routes = max(1, round(s * phi))
        tag.n_customers = 10 * tag.n_routes
        tag.pool_share = s / pool_total
    weights = [tg.n_routes for tg in tags]
    q_ev = 0.15 + sum(w * q for w, q in zip(weights, qc, strict=True)) / sum(weights)
    q_ev += sigma * noise.ev_z[t]
    val = rule.scorer.deferred_from_q(q_ev)
    if val is None or hist_mode:
        val = _hist_draw(noise.hist[t, 2], DEFERRED_HIST)
    return DeferredEvent(t, val, tags)


# -- metrics ----------------------------------------------------------------------------------


def tv(p: list[float], q: list[float]) -> float:
    return 0.5 * sum(abs(a - b) for a, b in zip(p, q, strict=True))


def spearman(x: list[float], y: list[float]) -> float:
    if len(set(x)) < 2 or len(set(y)) < 2:
        return 0.0
    from scipy.stats import spearmanr

    return float(spearmanr(x, y).statistic)


def quality_bounds(scenario: Scenario, horizon: int = 68) -> tuple[float, float]:
    """(uniform mean, best configuration) true quality at phase 0 of ``scenario``."""
    mu = scenario.mu
    other = sum(sum(mu[w]) / len(mu[w]) for w in ("k", "lambda", "solver"))
    other_best = sum(max(mu[w]) for w in ("k", "lambda", "solver"))
    pars = []
    for pi, mw in enumerate(("vertex_method", "route_method")):
        pars.append((mu["paradigm"][pi], sum(mu[mw]) / len(mu[mw]), max(mu[mw])))
    uni = other + sum(a + b for a, b, _ in pars) / 2.0
    best = other_best + max(a + c for a, _, c in pars)
    return uni, best


@dataclass
class CellSummary:
    scenario: str
    rule: str
    sigma: float
    horizon: int
    n: int
    top_ratio: dict[str, float]  # median max prob x A per wheel
    tv_seeds: dict[str, float]  # mean TV between replicates of the same mu (groups of 3)
    lead_route: float | None  # share of replicates where route leads vertex at the end
    spearman_med: dict[str, float]  # median within-run Spearman (final prob vs true effect)
    quality_gain: float | None  # (mean draw q - uniform) / (best - uniform)
    clipped_share: float
    negative_share: float

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def summarize(
    results: list[RunResult], scenario: Scenario, rule_name: str, sigma: float, horizon: int
) -> CellSummary:
    wheels = scenario.wheels()
    top: dict[str, float] = {}
    tvs: dict[str, float] = {}
    sp: dict[str, float] = {}
    for w, spec in wheels.items():
        top[w] = float(np.median([max(r.final_probs[w]) * spec.n_arms for r in results]))
        pairs = []
        for g in range(0, len(results) - 2, 3):
            trio = results[g : g + 3]
            pairs += [
                tv(trio[a].final_probs[w], trio[b].final_probs[w])
                for a in range(3) for b in range(a + 1, 3)
            ]
        tvs[w] = float(np.mean(pairs)) if pairs else float("nan")
        mu_w = scenario.mu[w]
        if max(mu_w) > min(mu_w):
            sp[w] = float(np.median([spearman(r.final_probs[w], mu_w) for r in results]))
    uni, best = quality_bounds(scenario)
    gain = None
    if best > uni:
        mq = float(np.mean([r.mean_true_quality for r in results]))
        gain = (mq - uni) / (best - uni)
    lead = None
    if scenario.name.startswith(("S2", "S4")):
        lead = float(np.mean([r.paradigm_route_prob > 0.5 for r in results]))
    if scenario.name.startswith("S5"):
        lead = float(np.mean([int(np.argmax(r.final_probs["k"])) == 0 for r in results]))
    cr = sum(r.credit_stats.get("credits", 0) for r in results) or 1
    return CellSummary(
        scenario.name, rule_name, sigma, horizon, len(results), top, tvs, lead, sp, gain,
        sum(r.credit_stats.get("clipped", 0) for r in results) / cr,
        sum(r.credit_stats.get("negative", 0) for r in results) / cr,
    )


RuleFactory = Callable[[dict[str, WheelSpec]], CreditRule]


def run_cell(
    factory: RuleFactory,
    scenario: Scenario,
    sigma: float,
    horizon: int,
    n_replicates: int,
    *,
    base_seed: int = 20261130,
    hist_mode: bool = False,
    deferred: bool = True,
) -> CellSummary:
    """Run ``n_replicates`` replicates. Noise depends on (scenario, sigma, horizon, replicate)
    only, so every rule sees the same outcomes."""
    key = zlib.crc32(f"{scenario.name}|{horizon}".encode())
    root = np.random.SeedSequence([base_seed, key])
    kids = root.spawn(n_replicates)
    results = []
    name = ""
    for i, ss in enumerate(kids):
        rule = factory(scenario.wheels())
        name = rule.name
        noise = make_noise(ss, WARMUP + horizon)
        results.append(
            run_replicate(
                rule, scenario, sigma, horizon, noise, policy_seed=base_seed + 7919 * i,
                hist_mode=hist_mode, deferred=deferred,
            )
        )
    return summarize(results, scenario, name, sigma, horizon)
