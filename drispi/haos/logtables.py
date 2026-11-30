"""Derived HAOS tables built from ``run.jsonl`` logs (spec section 7.4).

Three tables, with the v1 column layout kept and v2 columns appended:

* ``haos_wheel_state``: one row per run, iteration, wheel and arm.
* ``haos_immediate_credits``: one row per immediate credit (channel ``dr`` or ``bg``).
* ``haos_deferred_credits``: one row per SC/SP event (v1) or per event and tag (v2).

Logs written by the v2 code carry ``haos_credit`` events, which are read
directly. Logs of the thesis campaign (v1) do not log rewards. Their rewards
are rebuilt by replaying the logged costs through the v1 reward function, in
log order (``replay_v1_credits``).
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

WARMUP_DEFAULT = 10

WHEEL_NAMES = {
    "level_1_k": "k",
    "level_2_lambda_demand": "lambda",
    "level_3_paradigm": "paradigm",
    "level_4a_vertex_method": "vertex_method",
    "level_4b_route_method": "route_method",
    "level_5_solver": "solver",
}
_PARADIGM_FULL = {"vb": "vertex", "rb": "route", "vertex": "vertex", "route": "route"}

WHEEL_STATE_COLUMNS = [
    "run_id", "instance", "seed", "iteration", "wheel", "arm", "arm_index",
    "n_arms", "weight", "probability", "min_weight",
]
IMMEDIATE_COLUMNS = [
    "run_id", "instance", "seed", "credited_iteration", "channel", "reward",
    "apply_iteration", "k", "lambda_demand", "paradigm", "method", "solver",
]
IMMEDIATE_V2_COLUMNS = [
    "mode", "shadow", "candidate_cost", "ref_cost", "outcome_pp", "baseline",
    "credit", "clipped",
    "p_draw_k", "p_draw_lambda", "p_draw_paradigm", "p_draw_method", "p_draw_solver",
]
DEFERRED_COLUMNS = ["run_id", "instance", "seed", "apply_iteration", "reward"]
DEFERRED_V2_COLUMNS = [
    "tag_iteration", "tag_k", "tag_lambda", "tag_paradigm", "tag_method", "tag_solver",
    "n_routes", "n_customers", "pool_share", "share", "credit",
]


@dataclass(frozen=True)
class RunRef:
    run_id: str
    instance: str
    seed: int
    path: Path


def fmt(x: Any) -> str:
    """Number formatting of the committed tables (12 significant digits)."""
    if x is None:
        return ""
    if isinstance(x, bool):
        return "true" if x else "false"
    if isinstance(x, int):
        return str(x)
    if isinstance(x, float):
        return f"{x:.12g}"
    return str(x)


def find_runs(root: Path) -> list[RunRef]:
    """``<root>/<instance>/seed<seed>/<label>/run.jsonl``, sorted by run id."""
    refs: list[RunRef] = []
    for p in Path(root).glob("*/seed*/*/run.jsonl"):
        m = re.fullmatch(r"seed(\d+)", p.parent.parent.name)
        if m is None:
            continue
        instance = p.parent.parent.parent.name
        seed = int(m.group(1))
        refs.append(RunRef(f"{instance}__seed{seed}", instance, seed, p))
    return sorted(refs, key=lambda r: r.run_id)


def load_events(path: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _warmup(events: list[dict[str, Any]]) -> int:
    for e in events:
        if e.get("type") == "config":
            return int(e["config"]["haos"].get("haos_warmup", WARMUP_DEFAULT))
    return WARMUP_DEFAULT


def _rewards(events: list[dict[str, Any]]) -> dict[str, float]:
    for e in events:
        if e.get("type") == "config":
            r = e["config"]["haos_rewards"]
            return {
                "new_best": r["haos_reward_new_best"],
                "improvement": r["haos_reward_improvement"],
                "no_improvement": r["haos_reward_no_improvement"],
                "no_solution": r["haos_reward_no_solution"],
                "d_new_best": r["haos_deferred_new_best"],
                "d_improvement": r["haos_deferred_improvement"],
                "d_no_improvement": r["haos_deferred_no_improvement"],
            }
    return {
        "new_best": 10.0, "improvement": 4.0, "no_improvement": 1.0, "no_solution": 0.0,
        "d_new_best": 7.0, "d_improvement": 3.0, "d_no_improvement": 0.0,
    }


def v1_reward(
    cost: float | None, best: float, last: float, rw: dict[str, float], *, deferred: bool = False
) -> float:
    """The v1 three-level reward (``HAOS.compute_reward``)."""
    p = "d_" if deferred else ""
    if cost is None:
        return rw["d_no_improvement"] if deferred else rw["no_solution"]
    if cost < best:
        return rw[p + "new_best"]
    if cost < last:
        return rw[p + "improvement"]
    return rw[p + "no_improvement"]


# -- wheel state --------------------------------------------------------------


def wheel_state_rows(ref: RunRef, events: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    """Rows ordered by wheel, then iteration, then arm (the committed layout)."""
    mode = None
    snaps: list[dict[str, Any]] = []
    for e in events:
        if e.get("type") != "haos_roll":
            continue
        if "levels" not in e:
            mode = e.get("mode", mode)
            continue
        snaps.append(e)
    for level, name in WHEEL_NAMES.items():
        for e in snaps:
            w = e["levels"][level]
            n = len(w["values"])
            for i, (v, wt, p) in enumerate(
                zip(w["values"], w["raw_weights"], w["probabilities"], strict=True)
            ):
                yield {
                    "run_id": ref.run_id, "instance": ref.instance, "seed": ref.seed,
                    "iteration": e["iteration"], "wheel": name, "arm": v, "arm_index": i,
                    "n_arms": n, "weight": wt, "probability": p,
                    "min_weight": w["min_weight"], "mode": e.get("mode", mode or "haos"),
                }


# -- credits --------------------------------------------------------------------


def _draw_info(events: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    """First ``haos_roll`` emission per iteration (the draw)."""
    info: dict[int, dict[str, Any]] = {}
    for e in events:
        if e.get("type") == "haos_roll" and "levels" not in e and e["iteration"] not in info:
            info[e["iteration"]] = e
    return info


def replay_v1_credits(
    events: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Rebuild v1 immediate and deferred credits from the logged costs.

    Walks the log in order and keeps the two reference costs of the v1 reward:
    the live incumbent and ``_last_cost`` (overwritten by every applied
    candidate). Returns ``(immediate, deferred)`` as dicts without run columns.
    """
    warm = _warmup(events)
    rw = _rewards(events)
    draws = _draw_info(events)
    k_requested: dict[int, int] = {}
    best = float("inf")
    last = float("inf")
    immediate: list[dict[str, Any]] = []
    deferred: list[dict[str, Any]] = []

    def selection(it: int) -> dict[str, Any]:
        d = draws.get(it, {})
        return {
            "k": k_requested.get(it, d.get("k")),
            "lambda_demand": d.get("lambda_demand"),
            "paradigm": _PARADIGM_FULL.get(d.get("paradigm"), d.get("paradigm")),
            "method": d.get("method"),
            "solver": d.get("solver"),
        }

    for e in events:
        t = e.get("type")
        if t == "dr_apply":
            it = e["iteration"]
            k_requested[it] = e.get("k_requested")
            cost = float(e["dr_cost"])
            incumbent = e.get("incumbent_cost")
            ref = best if incumbent is None else float(incumbent)
            reward = v1_reward(cost, ref, last, rw)
            if it >= warm:
                immediate.append(
                    {
                        "credited_iteration": it, "channel": "dr", "reward": reward,
                        "apply_iteration": it, "candidate_cost": cost, "ref_cost": incumbent,
                        **selection(it),
                    }
                )
            last = cost
            best = min(ref, cost)
        elif t == "bg_apply":
            cost = e.get("bg_cost")
            if cost is None:
                continue
            cost = float(cost)
            reward = v1_reward(cost, best, last, rw)
            credited = e.get("haos_credited_iteration")
            if credited is not None:
                immediate.append(
                    {
                        "credited_iteration": credited, "channel": "bg", "reward": reward,
                        "apply_iteration": e["bg_ails_apply_iteration"], "candidate_cost": cost,
                        "ref_cost": (
                            float(draws[credited]["incumbent_at_draw"])
                            if credited in draws and draws[credited].get("incumbent_at_draw")
                            else None
                        ),
                        **selection(credited),
                    }
                )
            last = cost
            best = min(best, cost)
        elif t == "spsc_apply":
            final = e.get("final_cost")
            if final is None:
                continue
            final = float(final)
            reward = v1_reward(final, best, last, rw, deferred=True)
            if e["apply_iteration"] >= warm:
                deferred.append({"apply_iteration": e["apply_iteration"], "reward": reward})
            if e.get("adopted"):
                best = min(best, final)
            last = final
    immediate.sort(key=lambda r: (r["channel"] != "dr", r["credited_iteration"]))
    return immediate, deferred


def credit_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [e for e in events if e.get("type") == "haos_credit"]


def immediate_rows(ref: RunRef, events: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    base = {"run_id": ref.run_id, "instance": ref.instance, "seed": ref.seed}
    logged = credit_events(events)
    if logged:
        draws = _draw_info(events)
        for e in logged:
            if e["channel"] == "deferred":
                continue
            ci = e["credited_iteration"]
            pw = {w["wheel"]: w for w in e["per_wheel"]}
            d = draws.get(ci, {})
            row = {
                **base,
                "credited_iteration": ci,
                "channel": "dr" if e["channel"] in ("dr", "immediate") else e["channel"],
                "reward": e["reward"],
                "apply_iteration": e["apply_iteration"],
                "k": d.get("k_rolled", d.get("k")),
                "lambda_demand": d.get("lambda_demand"),
                "paradigm": _PARADIGM_FULL.get(d.get("paradigm"), d.get("paradigm")),
                "method": d.get("method"),
                "solver": d.get("solver"),
                "mode": d.get("mode", "haos"),
                "shadow": e.get("shadow"),
                "candidate_cost": e.get("candidate_cost"),
                "ref_cost": e.get("ref_cost"),
                "outcome_pp": e.get("outcome_pp"),
                "baseline": e.get("baseline"),
                "credit": e["reward"],
                "clipped": any(w.get("clipped") for w in e["per_wheel"]),
            }
            for wheel in ("k", "lambda", "paradigm", "method", "solver"):
                row[f"p_draw_{wheel}"] = pw.get(wheel, {}).get("p_draw")
            yield row
        return
    imm, _ = replay_v1_credits(events)
    for r in imm:
        yield {**base, **r}


def deferred_rows(ref: RunRef, events: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    base = {"run_id": ref.run_id, "instance": ref.instance, "seed": ref.seed}
    logged = [e for e in credit_events(events) if e["channel"] == "deferred"]
    if logged:
        spsc = {e["apply_iteration"]: e for e in events if e.get("type") == "spsc_apply"}
        for e in logged:
            tag_list = spsc.get(e["apply_iteration"], {}).get("deferred_tags")
            if tag_list is None and e.get("parts"):  # sync logs carry the summary in the credit
                tag_list = e["parts"][0].get("deferred_tags")
            tags = {t["tag_iteration"]: t for t in tag_list or []}
            t = tags.get(e.get("tag_iteration"), {})
            yield {
                **base,
                "apply_iteration": e["apply_iteration"],
                "reward": e["reward"],
                "tag_iteration": e.get("tag_iteration"),
                "tag_k": t.get("k"), "tag_lambda": t.get("lambda"),
                "tag_paradigm": t.get("paradigm"), "tag_method": t.get("method"),
                "tag_solver": t.get("solver"),
                "n_routes": t.get("n_routes"), "n_customers": t.get("n_customers"),
                "pool_share": t.get("pool_share"), "share": e.get("share"),
                "credit": e["reward"],
            }
        return
    _, d = replay_v1_credits(events)
    for r in d:
        yield {**base, **r}
