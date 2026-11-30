#!/usr/bin/env python3
"""Log replay of HAOS credit rules on the thesis campaign (spec section 8b).

Steps, all on ``data/results/lagrange_benchmark`` (300 ``run.jsonl`` files):

1. per-draw table (22,173 draws with a BG-AILS candidate), written as CSV;
2. self-check: the v1 rule, replayed up to the first deferred credit of each
   run, reproduces the logged wheel snapshots;
3. stage-order test: v1 buckets with ``_last_cost`` replayed against buckets
   with ``C_t`` as reference;
4. per-rule replay of the candidate variants: reward distribution, negative
   credit share, ``1/p`` sizes, floor truncation, drift of the baseline, and
   the within-run Spearman between final counterfactual probability and AQ
   arm quality (v1 on the real logs: 0.030 to 0.081, HW-06).

Outputs: ``data/results/haos_v2_validation/replay_*``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from drispi.haos.logtables import fmt, find_runs  # noqa: E402
from drispi.haos.replay import (  # noqa: E402
    DRAW_COLUMNS,
    aq_spearman,
    drift_slopes,
    extract_run,
    logged_final_probs,
    pooled_credit_stats,
    replay_rule,
    wheel_specs_of,
)
from drispi.haos.rules.candidates import VARIANTS, build_variant  # noqa: E402

OUT = Path("data/results/haos_v2_validation")
WHEELS = ("k", "lambda", "paradigm", "vertex_method", "route_method", "solver")


def _work(args):
    ref, labels = args
    run = extract_run(ref)
    specs = wheel_specs_of(run)
    out: dict = {"run_id": ref.run_id, "rows": run.draws, "variants": {}}
    out["logged_spearman"] = aq_spearman(run, logged_final_probs(run))
    # self-check of the v1 replay against the logged snapshots, before the first deferred credit
    rule = build_variant("v1", specs)
    res = replay_rule(rule, run, track_probs=True, stop_before_deferred=True)
    worst = 0.0
    n_cmp = 0
    from drispi.haos.logtables import WHEEL_NAMES

    for it, probs in res.probs_by_iter.items():
        snap = run.snapshots.get(it)
        if snap is None:
            continue
        # the logged snapshot of iteration t contains the BG credit of t-1, which the replay
        # applies at the start of iteration t, so compare once t has been fully replayed
        for lv, name in WHEEL_NAMES.items():
            lp = snap[lv]["probabilities"]
            worst = max(worst, max(abs(a - b) for a, b in zip(lp, probs[name], strict=True)))
        n_cmp += 1
    out["selfcheck"] = {"worst_abs_prob_diff": worst, "iterations_compared": n_cmp}
    for label in labels:
        rule = build_variant(label, specs)
        r = replay_rule(rule, run)
        c = r.credits
        out["variants"][label] = {
            "reward": np.array(c["reward"], dtype=float),
            "credit": np.array(c["credit"], dtype=float),
            "p": np.array(c["p"], dtype=float),
            "clipped": np.array(c["clipped"], dtype=bool),
            "iteration": np.array(c["iteration"], dtype=float),
            "baseline": np.array(c["baseline"], dtype=float),
            "spearman": aq_spearman(run, r.final_probs),
            "route_leads": bool(r.final_probs["paradigm"][1] > r.final_probs["paradigm"][0]),
            "top_ratio": {w: max(r.final_probs[w]) * len(r.final_probs[w]) for w in WHEELS},
        }
    return out


class _Pool:
    """Minimal container so ``pooled_credit_stats`` and ``drift_slopes`` can be reused."""

    def __init__(self, v: dict) -> None:
        self.credits = {
            "reward": v["reward"], "credit": v["credit"], "p": v["p"], "clipped": v["clipped"],
            "iteration": v["iteration"], "baseline": v["baseline"],
        }


def stage_order(rows: list[dict]) -> dict:
    """Share of each v1 reward value per channel under the replayed ``_last_cost`` and under C_t."""
    out: dict = {}
    for ch in ("dr", "bg"):
        for ref in ("v1", "ct"):
            vals = [r[f"{ref}_{ch}_reward"] for r in rows if r[f"{ref}_{ch}_reward"] is not None
                    and not r["warmup"]]
            vals = np.array(vals)
            out[f"{ch}_{ref}"] = {
                "n": int(vals.size), "mean": float(vals.mean()),
                **{f"share_{int(v)}": float((vals == v).mean()) for v in (0, 1, 4, 10)},
            }
    pair = {}
    for ref in ("v1", "ct"):
        tot = [r[f"{ref}_dr_reward"] + r[f"{ref}_bg_reward"] for r in rows
               if r[f"{ref}_bg_reward"] is not None and not r["warmup"]]
        tot = np.array(tot)
        pair[ref] = {"share_R5": float((tot == 5).mean()), "mean": float(tot.mean()),
                     "n": int(tot.size)}
    out["per_draw_total"] = pair
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="data/results/lagrange_benchmark")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--rules", default="", help="comma-separated variant labels (default: all)")
    ap.add_argument("--limit", type=int, default=0, help="first N runs only (debug)")
    ns = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    refs = find_runs(Path(ns.root))
    if ns.limit:
        refs = refs[: ns.limit]
    labels = ns.rules.split(",") if ns.rules else [v[0] for v in VARIANTS]
    with ProcessPoolExecutor(ns.workers) as ex:
        outs = list(ex.map(_work, [(r, labels) for r in refs], chunksize=4))
    print(f"{len(outs)} runs")

    # 1. draw table
    rows = [r for o in outs for r in o["rows"]]
    with (OUT / "replay_draws.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(DRAW_COLUMNS)
        for r in rows:
            w.writerow([fmt(r.get(c)) for c in DRAW_COLUMNS])
    with_bg = [r for r in rows if r["bg_cost"] is not None]
    warm_bg = [r for r in with_bg if r["warmup"]]
    checks = [r["joint_check"] for r in rows if r.get("joint_check") is not None]
    no_idx = sum(1 for r in rows if r.get("idx_k") is None)
    summary: dict = {
        "runs": len(outs), "draws": len(rows), "draws_with_bg": len(with_bg),
        "warmup_draws_with_bg": len(warm_bg), "draws_without_bg": len(rows) - len(with_bg),
        "joint_prob_max_abs_error": max(checks) if checks else None,
        "draws_with_k_outside_wheel": no_idx,
    }
    print(json.dumps(summary, indent=2))

    # 2. self-check
    worst = max(o["selfcheck"]["worst_abs_prob_diff"] for o in outs)
    summary["selfcheck_v1_replay"] = {
        "worst_abs_prob_diff": worst,
        "iterations_compared": sum(o["selfcheck"]["iterations_compared"] for o in outs),
    }
    print("v1 replay vs logged snapshots (before first deferred):", summary["selfcheck_v1_replay"])

    # 3. stage-order test
    summary["stage_order"] = stage_order(rows)
    print(json.dumps(summary["stage_order"], indent=2))

    # 4. per-rule replay
    logged = {w: [o["logged_spearman"][w] for o in outs] for w in WHEELS}
    summary["logged_v1_spearman_median"] = {w: float(np.median(v)) for w, v in logged.items()}
    summary["logged_v1_spearman_mean"] = {w: float(np.mean(v)) for w, v in logged.items()}
    rules_out = {}
    for label in labels:
        pools = [_Pool(o["variants"][label]) for o in outs]
        stats = pooled_credit_stats(pools)
        raw, adj = drift_slopes(pools)
        sp = {w: float(np.mean([o["variants"][label]["spearman"][w] for o in outs]))
              for w in WHEELS}
        rules_out[label] = {
            **stats,
            "drift_slope_raw": raw, "drift_slope_adjusted": adj,
            "spearman_mean": sp,
            "route_leader_share": float(np.mean([o["variants"][label]["route_leads"] for o in outs])),
            "top_ratio_mean": {w: float(np.mean([o["variants"][label]["top_ratio"][w]
                                                 for o in outs])) for w in WHEELS},
        }
    summary["rules"] = rules_out
    (OUT / "replay_summary.json").write_text(json.dumps(summary, indent=2, default=float))

    lines = ["| rule | reward mean | sd | modal bin | neg credit | floor-trunc | 1/p p99 | 1/p max "
             "| |credit| p99 | slope raw -> adj | rho k | rho lam | rho vtx | rho rte | rho slv "
             "| route leads |", "|" + "---|" * 16]
    for label, s in rules_out.items():
        sp = s["spearman_mean"]
        lines.append(
            f"| {label} | {s['reward_mean']:.3g} | {s['reward_sd']:.3g} | {s['modal_bin_share']:.2f} "
            f"| {s['negative_credit_share']:.2f} | {s['floor_truncated_share']:.2f} "
            f"| {s['inv_p_p99']:.1f} | {s['inv_p_max']:.1f} | {s['credit_abs_p99']:.3g} "
            f"| {s['drift_slope_raw']:.3g} -> {s['drift_slope_adjusted']:.3g} "
            f"| {sp['k']:.2f} | {sp['lambda']:.2f} | {sp['vertex_method']:.2f} "
            f"| {sp['route_method']:.2f} | {sp['solver']:.2f} | {s['route_leader_share']:.2f} |"
        )
    lg = summary["logged_v1_spearman_mean"]
    lines.append(
        f"| logged v1 (real final snapshots) | | | | | | | | | | {lg['k']:.2f} | {lg['lambda']:.2f} "
        f"| {lg['vertex_method']:.2f} | {lg['route_method']:.2f} | {lg['solver']:.2f} | |"
    )
    (OUT / "replay_rules.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
