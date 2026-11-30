"""Log replay of credit rules on the thesis campaign (spec section 8b).

Builds the per-draw table from ``run.jsonl`` logs and replays candidate rules
along the logged draw sequence. The replay is off-policy: the draws came from
the v1 policy. It shows reward distributions, credit sizes and the ordering of
counterfactual weights against realized arm quality. It cannot show the
feedback loop of a rule that drives its own sampling.

Timing of the v1 pipeline, verified against the logs: the probabilities that
drew iteration ``t`` are the wheel snapshot of iteration ``t - 1`` (product of
the five selected probabilities equals the logged ``joint_prob``). In
iteration ``t`` the order is draw, drain of the BG result of ``t - 1``
(credit, no decay), DR credit of ``t``, deferred credits, one decay.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .logtables import (
    _PARADIGM_FULL,
    WHEEL_NAMES,
    RunRef,
    _rewards,
    _warmup,
    load_events,
    v1_reward,
)
from .rules import CreditInput, CreditRule, Outcome, Selection, WheelSpec

LEVEL_OF = {v: k for k, v in WHEEL_NAMES.items()}
# AQ adjusted arm means, pp (notes/haos_arm_quality.txt), keyed by arm value.
AQ_ARM = {
    "k": {2: -0.1815, 3: -0.2225, 4: -0.2483, 6: -0.2250, 8: -0.2514, 10: -0.1975},
    "lambda": {0.0: -0.2468, 0.2: -0.2660, 0.4: -0.2790, 0.6: -0.1867, 0.8: -0.2373, 1.0: -0.2720},
    "paradigm": {"vertex": -0.3008, "route": -0.1854},
    "vertex_method": {
        "kmeans": -0.2568, "agglomerative_avg": -0.3351, "agglomerative_complete": -0.3284,
        "kmedoids": -0.3511, "fcm": -0.2277,
    },
    "route_method": {"kmeans": -0.2050, "agglomerative_avg": -0.1781, "agglomerative_complete": -0.1860},
    "solver": {"pyvrp": -0.2998, "filo": -0.2719, "filo2": -0.2203, "ails2": -0.1638},
}

DRAW_COLUMNS = [
    "run_id", "instance", "seed", "iteration", "warmup",
    "k", "lambda_demand", "paradigm", "method", "solver",
    "idx_k", "idx_lambda", "idx_paradigm", "idx_method", "idx_solver",
    "p_k", "p_lambda", "p_paradigm", "p_method", "p_solver", "joint_prob", "joint_check",
    "ref_cost", "dr_cost", "bg_cost", "best_at_dr", "last_at_dr", "best_at_bg", "last_at_bg",
    "dr_adopted", "bg_adopted", "q_bg_pp", "q_dr_pp",
    "v1_dr_reward", "v1_bg_reward", "ct_dr_reward", "ct_bg_reward",
]


@dataclass
class RunData:
    ref: RunRef
    warmup: int
    draws: list[dict[str, Any]]
    snapshots: dict[int, dict[str, Any]]
    first_deferred_apply: int | None
    n_deferred: int


def _idx(values: list, v: Any) -> int | None:
    try:
        return values.index(v)
    except ValueError:
        return None


def extract_run(ref: RunRef, events: list[dict[str, Any]] | None = None) -> RunData:
    """Per-draw rows of one run. A row exists for every draw with a DR candidate."""
    events = load_events(ref.path) if events is None else events
    warm = _warmup(events)
    rw = _rewards(events)
    rolls: dict[int, dict[str, Any]] = {}
    snaps: dict[int, dict[str, Any]] = {}
    for e in events:
        if e.get("type") != "haos_roll":
            continue
        if "levels" in e:
            snaps[e["iteration"]] = e["levels"]
        elif e["iteration"] not in rolls:
            rolls[e["iteration"]] = e

    rows: dict[int, dict[str, Any]] = {}
    best = last = float("inf")
    first_def: int | None = None
    n_def = 0
    for e in events:
        t = e.get("type")
        if t == "dr_apply":
            it = e["iteration"]
            cost = float(e["dr_cost"])
            inc = e.get("incumbent_cost")
            r = rolls.get(it)
            if r is None:
                continue
            ref_cost = cost if inc is None else float(inc)
            best_in = float("inf") if inc is None else float(inc)
            rows[it] = {
                "run_id": ref.run_id, "instance": ref.instance, "seed": ref.seed,
                "iteration": it, "warmup": it < warm,
                "_roll": r, "ref_cost": ref_cost, "dr_cost": cost, "bg_cost": None,
                "best_at_dr": best_in, "last_at_dr": last,
                "best_at_bg": None, "last_at_bg": None,
                "dr_adopted": bool(e.get("adopted")), "bg_adopted": False,
            }
            last = cost
            best = min(best_in, cost)
        elif t == "bg_apply":
            cost = e.get("bg_cost")
            if cost is None:
                continue
            cost = float(cost)
            it = e.get("haos_credited_iteration")
            if it is None:  # warm-up draws are not credited, but their candidate exists
                it = e.get("bg_ails_launch_iteration")
            if it in rows:
                rows[it].update(
                    bg_cost=cost, best_at_bg=best, last_at_bg=last,
                    bg_adopted=bool(e.get("adopted")),
                )
            last = cost
            best = min(best, cost)
        elif t == "spsc_apply":
            final = e.get("final_cost")
            if final is None:
                continue
            final = float(final)
            n_def += 1
            if first_def is None:
                first_def = int(e["apply_iteration"])
            if e.get("adopted"):
                best = min(best, final)
            last = final

    out: list[dict[str, Any]] = []
    for it in sorted(rows):
        row = rows[it]
        r = row.pop("_roll")
        prev = snaps.get(it - 1)
        sel = _selection_probs(r, prev, snaps.get(0))
        row.update(sel)
        c_t, dr, bg = row["ref_cost"], row["dr_cost"], row["bg_cost"]
        row["q_bg_pp"] = None if bg is None else 100.0 * (c_t - bg) / c_t
        row["q_dr_pp"] = 100.0 * (c_t - dr) / c_t
        row["v1_dr_reward"] = v1_reward(dr, row["best_at_dr"], row["last_at_dr"], rw)
        row["ct_dr_reward"] = v1_reward(dr, row["best_at_dr"], c_t, rw)
        if bg is None:
            row["v1_bg_reward"] = row["ct_bg_reward"] = None
        else:
            row["v1_bg_reward"] = v1_reward(bg, row["best_at_bg"], row["last_at_bg"], rw)
            row["ct_bg_reward"] = v1_reward(bg, row["best_at_bg"], c_t, rw)
        out.append(row)
    return RunData(ref, warm, out, snaps, first_def, n_def)


def _selection_probs(
    roll: dict[str, Any], prev: dict[str, Any] | None, first: dict[str, Any] | None
) -> dict[str, Any]:
    """Selected arms and their draw-time probabilities (snapshot of the previous iteration)."""
    paradigm = _PARADIGM_FULL.get(roll["paradigm"], roll["paradigm"])
    levels = prev if prev is not None else first
    res: dict[str, Any] = {
        "k": roll["k"], "lambda_demand": roll["lambda_demand"], "paradigm": paradigm,
        "method": roll["method"], "solver": roll["solver"],
        "joint_prob": roll.get("joint_prob"),
    }
    if levels is None:
        return res
    mw = "level_4a_vertex_method" if paradigm == "vertex" else "level_4b_route_method"
    picks = {
        "k": ("level_1_k", roll["k"]),
        "lambda": ("level_2_lambda_demand", roll["lambda_demand"]),
        "paradigm": ("level_3_paradigm", paradigm),
        "method": (mw, roll["method"]),
        "solver": ("level_5_solver", roll["solver"]),
    }
    joint = 1.0
    for name, (lv, val) in picks.items():
        w = levels[lv]
        i = _idx(w["values"], val)
        res[f"idx_{name}"] = i
        if i is None:
            res[f"p_{name}"] = None
            joint = float("nan")
            continue
        # iteration 0 is drawn from the initial uniform weights
        p = w["probabilities"][i] if prev is not None else 1.0 / len(w["values"])
        res[f"p_{name}"] = p
        joint *= p
    jp = roll.get("joint_prob")
    res["joint_check"] = None if jp is None or joint != joint else abs(joint - jp)
    return res


# -- replay ---------------------------------------------------------------------------------


def wheel_specs_of(run: RunData) -> dict[str, WheelSpec]:
    """Wheel sizes of a run, from its first snapshot (the k wheel varies per instance)."""
    snap = run.snapshots[min(run.snapshots)]
    return {
        name: WheelSpec(name, len(snap[lv]["values"]), snap[lv]["min_weight"])
        for lv, name in WHEEL_NAMES.items()
    }


def _selection(row: dict[str, Any]) -> Selection | None:
    idx = [row.get(f"idx_{n}") for n in ("k", "lambda", "paradigm", "method", "solver")]
    if any(i is None for i in idx):
        return None
    return Selection(*idx)


@dataclass
class ReplayResult:
    credits: dict[str, list] = field(default_factory=dict)
    final_probs: dict[str, list[float]] = field(default_factory=dict)
    probs_by_iter: dict[int, dict[str, list[float]]] = field(default_factory=dict)


def replay_rule(
    rule: CreditRule, run: RunData, *, track_probs: bool = False, stop_before_deferred: bool = False
) -> ReplayResult:
    """Replay ``rule`` along the logged draws of one run (deferred events are skipped)."""
    res = ReplayResult(credits={
        k: [] for k in ("iteration", "channel", "wheel", "reward", "baseline", "p", "credit",
                        "clipped", "q")
    })
    pending: list[CreditInput] = []
    last_final = None

    def do(ci: CreditInput) -> None:
        for wc in rule.credit(ci):
            c = res.credits
            c["iteration"].append(ci.iteration)
            c["channel"].append(ci.channel)
            c["wheel"].append(wc.wheel)
            c["reward"].append(ci.value)
            c["baseline"].append(wc.baseline)
            c["p"].append(wc.p_draw)
            c["credit"].append(wc.credit)
            c["clipped"].append(wc.clipped)
            c["q"].append(ci.q)

    for row in run.draws:
        it = row["iteration"]
        if stop_before_deferred and run.first_deferred_apply is not None \
                and it >= run.first_deferred_apply:
            break
        sel = _selection(row)
        p = {n: row.get(f"p_{n}") for n in ("k", "lambda", "paradigm", "method", "solver")}
        for ci in pending:
            do(ci)
        pending = []
        if sel is None or any(v is None for v in p.values()):
            rule.end_iteration(it)
            continue
        bg = row["bg_cost"]
        out = Outcome(
            iteration=it, ref_draw=row["ref_cost"], dr_cost=row["dr_cost"], bg_cost=bg,
            best_at_dr=row["best_at_dr"], last_at_dr=row["last_at_dr"],
            best_at_bg=row["best_at_bg"], last_at_bg=row["last_at_bg"],
            prev_final=last_final,
        )
        events = rule.score(out)
        for e in events:
            if e.channel == "dr":
                do(CreditInput(it, "dr", sel, e.value, p, e.q))
        pending = [CreditInput(it, "bg", sel, e.value, p, e.q) for e in events if e.channel == "bg"]
        rule.end_iteration(it)
        last_final = bg if bg is not None else row["dr_cost"]
        if track_probs:
            res.probs_by_iter[it] = {w: list(rule.probabilities(w)) for w in rule.wheels}
    if not stop_before_deferred:
        for ci in pending:
            do(ci)
    res.final_probs = {w: list(rule.probabilities(w)) for w in rule.wheels}
    return res


def aq_spearman(run: RunData, probs: dict[str, list[float]]) -> dict[str, float]:
    """Spearman between final probabilities and AQ arm quality, on the arms AQ covers."""
    from scipy.stats import spearmanr

    snap = run.snapshots[max(run.snapshots)]
    out: dict[str, float] = {}
    for lv, name in WHEEL_NAMES.items():
        vals = snap[lv]["values"]
        xs, ys = [], []
        for v, p in zip(vals, probs[name], strict=True):
            q = AQ_ARM[name].get(v)
            if q is not None:
                xs.append(p)
                ys.append(q)
        if len(xs) >= 3 and len(set(xs)) > 1:
            out[name] = float(spearmanr(xs, ys).statistic)
        elif len(xs) >= 2 and len(set(xs)) > 1:
            out[name] = float(np.sign(xs[1] - xs[0]) * np.sign(ys[1] - ys[0]))
        else:
            out[name] = 0.0
    return out


def logged_final_probs(run: RunData) -> dict[str, list[float]]:
    snap = run.snapshots[max(run.snapshots)]
    return {name: list(snap[lv]["probabilities"]) for lv, name in WHEEL_NAMES.items()}


def iter_runs(refs: list[RunRef]) -> Iterator[RunData]:
    for ref in refs:
        yield extract_run(ref)


def pooled_credit_stats(results: list[ReplayResult]) -> dict[str, float]:
    """Pooled summaries of credits across runs."""
    rew = np.array([x for r in results for x in r.credits["reward"]], dtype=float)
    cred = np.array([x for r in results for x in r.credits["credit"]], dtype=float)
    p = np.array([x for r in results for x in r.credits["p"]], dtype=float)
    clipped = np.array([x for r in results for x in r.credits["clipped"]], dtype=bool)
    if rew.size == 0:
        return {}
    # unique credits are counted per (iteration, channel), five wheels each
    inv = 1.0 / p
    hist, edges = np.histogram(rew, bins=20)
    return {
        "n_wheel_credits": float(rew.size),
        "reward_mean": float(rew.mean()), "reward_sd": float(rew.std()),
        "reward_p10": float(np.quantile(rew, 0.1)), "reward_p50": float(np.quantile(rew, 0.5)),
        "reward_p90": float(np.quantile(rew, 0.9)),
        "modal_bin_share": float(hist.max() / rew.size),
        "negative_credit_share": float((cred < 0).mean()),
        "floor_truncated_share": float(clipped.mean()),
        "inv_p_p50": float(np.quantile(inv, 0.5)), "inv_p_p99": float(np.quantile(inv, 0.99)),
        "inv_p_max": float(inv.max()),
        "credit_abs_p50": float(np.quantile(np.abs(cred), 0.5)),
        "credit_abs_p99": float(np.quantile(np.abs(cred), 0.99)),
        "credit_abs_max": float(np.abs(cred).max()),
    }


def drift_slopes(results: list[ReplayResult]) -> tuple[float, float]:
    """Median within-run slope per iteration of the reward and the baseline-subtracted reward."""
    raw, adj = [], []
    for r in results:
        c = r.credits
        if len(c["iteration"]) < 20:
            continue
        it = np.array(c["iteration"], dtype=float)
        rew = np.array(c["reward"], dtype=float)
        base = np.array(c["baseline"], dtype=float)
        if np.ptp(it) == 0:
            continue
        raw.append(np.polyfit(it, rew, 1)[0])
        adj.append(np.polyfit(it, rew - base, 1)[0])
    return (float(np.median(raw)), float(np.median(adj))) if raw else (float("nan"),) * 2


def default_root() -> Path:
    return Path("data/results/lagrange_benchmark")
