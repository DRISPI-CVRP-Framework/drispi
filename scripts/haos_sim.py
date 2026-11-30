#!/usr/bin/env python3
"""Synthetic bandit test for HAOS credit rules (spec section 8a).

Subcommands
-----------
calibrate   Run the v1 rule in S0 with logged-histogram rewards and compare its
            final-wheel concentration (HW-05) and seed TV distance (HW-11) with
            the committed run logs.
grid        Run candidate rules over scenarios, noise levels and horizons.
report      Apply the L1-L5 and "does not learn" criteria to a finished grid.

Outputs go to ``data/results/haos_v2_validation/``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from drispi.haos.rules.candidates import VARIANT as _VARIANT  # noqa: E402
from drispi.haos.rules.candidates import VARIANTS as _VARIANTS  # noqa: E402
from drispi.haos.rules.candidates import AB_LABELS, build_variant  # noqa: E402
from drispi.haos.sim import (  # noqa: E402
    HORIZONS,
    SIGMAS,
    all_scenarios,
    run_cell,
)

OUT = Path("data/results/haos_v2_validation")
WHEEL_STATE = Path("data/results/haos_wheel_state.csv")

VARIANTS = _VARIANTS
VARIANT = _VARIANT


def _factory(label: str):  # noqa: D103
    def make(wheels):
        return build_variant(label, wheels)

    return make


def _job(args):
    label, scen, sigma, horizon, n, hist_mode, deferred = args
    sc = all_scenarios()[scen]
    cell = run_cell(
        _factory(label), sc, sigma, horizon, n, hist_mode=hist_mode, deferred=deferred
    )
    d = cell.to_dict()
    d["rule"] = label
    return d


def _real_reference() -> dict[str, dict[str, float]]:
    """Final-wheel concentration and seed TV of the committed logs (HW-05, HW-11)."""
    import pandas as pd

    if not WHEEL_STATE.exists():
        return {}
    w = pd.read_csv(
        WHEEL_STATE,
        usecols=["run_id", "instance", "iteration", "wheel", "arm_index", "n_arms", "probability"],
    )
    last = w[w.iteration == w.groupby("run_id").iteration.transform("max")]
    out: dict[str, dict[str, float]] = {}
    for wh, g in last.groupby("wheel"):
        piv = g.pivot_table(index="run_id", columns="arm_index", values="probability")
        n_arms = g.groupby("run_id").n_arms.first()
        ratio = piv.max(axis=1) * n_arms
        inst = g.groupby("run_id").instance.first()
        tvs = []
        for _, runs in inst.groupby(inst).groups.items():
            r = list(runs)
            for a in range(len(r)):
                for b in range(a + 1, len(r)):
                    pa, pb = piv.loc[r[a]].dropna(), piv.loc[r[b]].dropna()
                    if len(pa) == len(pb):
                        tvs.append(0.5 * float(np.abs(pa.values - pb.values).sum()))
        out[wh] = {"top_ratio_mean": float(ratio.mean()), "top_ratio_median": float(ratio.median()),
                   "tv": float(np.mean(tvs)), "mean_arms": float(n_arms.mean())}
    return out


def cmd_calibrate(ns) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    real = _real_reference()
    jobs = [("v1", "S0", 0.10, h, ns.reps, True, True) for h in HORIZONS]
    jobs += [("v1", "S0", s, 68, ns.reps, False, True) for s in SIGMAS]
    with ProcessPoolExecutor(ns.workers) as ex:
        cells = list(ex.map(_job, jobs))
    rows = []
    for c, j in zip(cells, jobs, strict=True):
        rows.append({"mode": "histogram" if j[5] else "model", **c})
    ref68 = next(c for c, j in zip(cells, jobs, strict=True) if j[3] == 68 and j[5])
    verdict = {}
    for wh, r in real.items():
        sim_top, sim_tv = ref68["top_ratio"][wh], ref68["tv_seeds"][wh]
        verdict[wh] = {
            "real_top_ratio": r["top_ratio_mean"], "sim_top_ratio": sim_top,
            "real_tv": r["tv"], "sim_tv": sim_tv,
        }
    spec_top = [sim for sim in ref68["top_ratio"].values()]
    spec_tv = list(ref68["tv_seeds"].values())
    summary = {
        "reps": ns.reps,
        "spec_band_top_ratio": [1.4, 1.9],
        "spec_band_tv": [0.21, 0.31],
        "sim_top_ratio_range": [min(spec_top), max(spec_top)],
        "sim_tv_range": [min(spec_tv), max(spec_tv)],
        "in_band_top_ratio": all(1.4 - 0.05 <= x <= 1.9 + 0.05 for x in spec_top),
        "in_band_tv": all(0.21 - 0.03 <= x <= 0.31 + 0.03 for x in spec_tv),
        "per_wheel_vs_real": verdict,
        "cells": rows,
    }
    (OUT / "calibration.json").write_text(json.dumps(summary, indent=2))
    print(f"S0, v1, logged-histogram rewards, horizon 68, {ns.reps} replicates")
    print(f"{'wheel':14s} {'top sim':>8s} {'top real':>9s} {'TV sim':>7s} {'TV real':>8s}")
    for wh, v in verdict.items():
        print(f"{wh:14s} {v['sim_top_ratio']:8.2f} {v['real_top_ratio']:9.2f} "
              f"{v['sim_tv']:7.3f} {v['real_tv']:8.3f}")
    print(f"top ratio range {summary['sim_top_ratio_range']}, band {summary['spec_band_top_ratio']}:"
          f" in band = {summary['in_band_top_ratio']}")
    print(f"TV range {summary['sim_tv_range']}, band {summary['spec_band_tv']}:"
          f" in band = {summary['in_band_tv']}")
    return 0


GRID_SCENARIOS = ("S0", "S1", "S2", "S2lo", "S3x2", "S3x4", "S4", "S5_k7", "S5_k8", "S5_k10")


def cmd_grid(ns) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    if ns.rules == "ab":
        labels = list(AB_LABELS)
    else:
        labels = [v[0] for v in VARIANTS] if not ns.rules else ns.rules.split(",")
    scens = ns.scenarios.split(",") if ns.scenarios else list(GRID_SCENARIOS)
    sigmas = [float(s) for s in ns.sigmas.split(",")] if ns.sigmas else list(SIGMAS)
    horizons = [int(h) for h in ns.horizons.split(",")] if ns.horizons else list(HORIZONS)
    jobs = [
        (lab, sc, s, h, ns.reps, False, not ns.no_deferred)
        for lab in labels for sc in scens for s in sigmas for h in horizons
    ]
    print(f"{len(jobs)} cells x {ns.reps} replicates", flush=True)
    rows = []
    with ProcessPoolExecutor(ns.workers) as ex:
        for i, d in enumerate(ex.map(_job, jobs, chunksize=2), 1):
            rows.append(d)
            if i % 100 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)
    path = OUT / ns.out
    path.write_text(json.dumps(rows))
    print(f"wrote {path} ({len(rows)} cells)")
    return 0


# -- criteria ---------------------------------------------------------------------------------


def _binom_ci(p: float, n: int) -> tuple[float, float]:
    half = 1.96 * math.sqrt(0.25 / n)
    return 0.5 - half, 0.5 + half


def _find(cells, rule, scen, sigma, horizon):
    for c in cells:
        if (c["rule"], c["scenario"], c["horizon"]) == (rule, scen, horizon) and math.isclose(
            c["sigma"], sigma
        ):
            return c
    return None


def evaluate(cells: list[dict], rule: str, sigma: float, horizon: int = 68) -> dict:
    """L1-L5 and the "does not learn" tests of spec 8a for one rule and noise level."""
    s0 = _find(cells, rule, "S0", sigma, horizon)
    s1 = _find(cells, rule, "S1", sigma, horizon)
    s2 = _find(cells, rule, "S2", sigma, horizon)
    s5a = _find(cells, rule, "S5_k7", sigma, horizon)
    s5b = _find(cells, rule, "S5_k10", sigma, horizon)
    res: dict = {"rule": rule, "sigma": sigma, "horizon": horizon}
    if s2 and s2["lead_route"] is not None:
        res["L1_lead"] = s2["lead_route"]
        res["L1"] = s2["lead_route"] >= 2.0 / 3.0
        lo, hi = _binom_ci(0.5, s2["n"])
        res["L1_null"] = lo <= s2["lead_route"] <= hi
    if s1:
        wheels = [w for w, v in s1["spearman_med"].items() if _spread(w) > sigma]
        sp = {w: s1["spearman_med"][w] for w in wheels}
        res["L2_wheels"] = sp
        res["L2"] = bool(sp) and min(sp.values()) >= 0.3
        res["L2_null"] = bool(sp) and max(sp.values()) <= 0.1
        res["L2_na"] = not sp
        res["L3_gain"] = s1["quality_gain"]
        res["L3"] = s1["quality_gain"] is not None and s1["quality_gain"] >= 0.25
    if s0:
        res["L4_s0_top"] = s0["top_ratio"]
        res["L4_s0"] = max(s0["top_ratio"].values()) <= 1.2
        res["S0_top_mean"] = float(np.mean(list(s0["top_ratio"].values())))
        res["S0_in_v1_band"] = res["S0_top_mean"] >= 1.4
    if s0 and s1:
        tv0 = float(np.mean(list(s0["tv_seeds"].values())))
        tv1 = float(np.mean(list(s1["tv_seeds"].values())))
        res["L4_tv"] = (tv1, tv0)
        res["L4_s1"] = tv1 < tv0
        res["L4"] = res["L4_s0"] and res["L4_s1"]
    if s5a and s5b and s5a["lead_route"] is not None:
        drop = s5a["lead_route"] - s5b["lead_route"]
        res["L5_drop_pp"] = 100.0 * drop
        res["L5"] = drop <= 0.10
    for name, key in (("S4", "S4_route_final"), ("S2lo", "S2lo_lead")):
        c = _find(cells, rule, name, sigma, horizon)
        if c and c["lead_route"] is not None:
            res[key] = c["lead_route"]
    for name, key in (("S3x2", "S3x2_gain"), ("S3x4", "S3x4_gain")):
        c = _find(cells, rule, name, sigma, horizon)
        if c and c["quality_gain"] is not None:
            res[key] = c["quality_gain"]
    c = _find(cells, rule, "S1", sigma, horizon)
    if c:
        res["clipped_share"], res["negative_share"] = c["clipped_share"], c["negative_share"]
    keys = ("L1", "L2", "L3", "L4", "L5")
    passed = [res.get(k) for k in keys]
    applicable = [p for p in passed if p is not None]
    if res.get("L2_na"):
        applicable = [res.get(k) for k in ("L1", "L3", "L4", "L5") if res.get(k) is not None]
    nulls = [res.get("L1_null"), res.get("S0_in_v1_band"), res.get("L2_null")]
    if applicable and all(applicable):
        res["verdict"] = "learns"
    elif any(n is True for n in nulls):
        res["verdict"] = "does not learn"
    else:
        res["verdict"] = "inconclusive"
    return res


def _spread(wheel: str) -> float:
    from drispi.haos.sim import AQ

    v = AQ[wheel]
    return max(v) - min(v)


def _fmt(x, spec=".2f"):
    return "" if x is None else format(x, spec)


def cmd_report(ns) -> int:
    cells: list[dict] = []
    for name in ns.inp.split(","):
        cells += json.loads((OUT / name).read_text())
    order = [v[0] for v in VARIANTS] + AB_LABELS
    cells = [c for c in cells if c["rule"] in order]
    rules = sorted({c["rule"] for c in cells}, key=order.index)
    sigmas = sorted({c["sigma"] for c in cells})
    horizons = sorted({c["horizon"] for c in cells})
    allrows = []
    for h in horizons:
        rows = [evaluate(cells, r, s, h) for r in rules for s in sigmas]
        allrows += rows
        lines = [f"# HAOS v2 synthetic test: criteria at horizon {h}", "",
                 "L1 lead: share of S2 replicates where route leads. L2: minimum median Spearman on "
                 "wheels with spread above sigma. L3: gain over uniform as a share of the best-uniform "
                 "gap (S1). L4: S0 max top-arm ratio, and mean seed TV in S1 against S0. L5: drop in "
                 "k-wheel lead rate from 7 to 10 arms (pp). S4: share of replicates where route leads "
                 "at the end of the reversal scenario. S3x2/S3x4: L3 gain with spreads times 2 and 4. "
                 "trunc: floor-truncated share of credits in S1.", "",
                 "| rule | sigma | L1 | L2 | L3 | L4 S0 | TV S1/S0 | L5 | S4 | S2lo | S3x2 | S3x4 "
                 "| trunc | verdict |", "|" + "---|" * 14]
        for r in rows:
            l2 = "n/a" if r.get("L2_na") else _fmt(min(r["L2_wheels"].values())) if r.get("L2_wheels") else ""
            tv = r.get("L4_tv")
            lines.append(
                f"| {r['rule']} | {r['sigma']} | {_fmt(r.get('L1_lead'))} | {l2} | "
                f"{_fmt(r.get('L3_gain'))} | "
                f"{_fmt(max(r['L4_s0_top'].values()) if 'L4_s0_top' in r else None)} | "
                f"{f'{tv[0]:.3f}/{tv[1]:.3f}' if tv else ''} | {_fmt(r.get('L5_drop_pp'), '.0f')} | "
                f"{_fmt(r.get('S4_route_final'))} | {_fmt(r.get('S2lo_lead'))} | "
                f"{_fmt(r.get('S3x2_gain'))} | {_fmt(r.get('S3x4_gain'))} | "
                f"{_fmt(r.get('clipped_share'))} | {r['verdict']} |"
            )
        (OUT / f"{ns.prefix}_h{h}.md").write_text("\n".join(lines) + "\n")
    (OUT / f"{ns.prefix}_criteria.json").write_text(json.dumps(allrows, indent=2, default=float))
    for r in [x for x in allrows if x["horizon"] == 68 and x["verdict"] == "learns"]:
        print("learns:", r["rule"], r["sigma"])
    print(f"wrote {ns.prefix}_h*.md for horizons {horizons}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate")
    c.add_argument("--reps", type=int, default=3000)
    c.add_argument("--workers", type=int, default=8)
    c.set_defaults(fn=cmd_calibrate)
    g = sub.add_parser("grid")
    g.add_argument("--reps", type=int, default=1000)
    g.add_argument("--workers", type=int, default=8)
    g.add_argument("--rules", default="")
    g.add_argument("--scenarios", default="")
    g.add_argument("--sigmas", default="")
    g.add_argument("--horizons", default="")
    g.add_argument("--no-deferred", action="store_true")
    g.add_argument("--out", default="sim_cells.json")
    g.set_defaults(fn=cmd_grid)
    r = sub.add_parser("report")
    r.add_argument("--prefix", default="sim_report")
    r.add_argument("--inp", default="sim_core.json,sim_extra.json",
                   help="comma-separated cell files in the output directory")
    r.set_defaults(fn=cmd_report)
    ns = ap.parse_args(argv)
    return ns.fn(ns)


if __name__ == "__main__":
    raise SystemExit(main())
