"""Table builders: committed v1 CSVs are reproduced from run logs; v2 logs build too."""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import pytest

from drispi.haos import logtables as lt

ROOT = Path("data/results/lagrange_benchmark")
COMMITTED = Path("data/results")
HAVE_DATA = ROOT.exists() and (COMMITTED / "haos_immediate_credits.csv").exists()


def _same(a: str, b: str) -> bool:
    if a == b:
        return True
    try:
        return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-12)
    except ValueError:
        return False


def _committed(name: str, run_ids: set[str]) -> list[dict[str, str]]:
    with (COMMITTED / name).open(encoding="utf-8") as fh:
        return [r for r in csv.DictReader(fh) if r["run_id"] in run_ids]


def _rows(fn, refs, cols):
    out = []
    for ref in refs:
        ev = lt.load_events(ref.path)
        out += [{c: lt.fmt(r.get(c)) for c in cols} for r in fn(ref, ev)]
    return out


@pytest.mark.skipif(not HAVE_DATA, reason="thesis campaign data not available")
@pytest.mark.parametrize(
    ("fn_name", "csv_name", "cols"),
    [
        ("wheel_state_rows", "haos_wheel_state.csv", lt.WHEEL_STATE_COLUMNS),
        ("immediate_rows", "haos_immediate_credits.csv", lt.IMMEDIATE_COLUMNS),
        ("deferred_rows", "haos_deferred_credits.csv", lt.DEFERRED_COLUMNS),
    ],
)
def test_builder_reproduces_committed_csv(fn_name, csv_name, cols) -> None:
    refs = lt.find_runs(ROOT)
    refs = [r for r in refs if r.instance in {"X-n1048-k237", "X-n1094-k157"}][:3]
    assert refs
    produced = _rows(getattr(lt, fn_name), refs, cols)
    expected = _committed(csv_name, {r.run_id for r in refs})
    assert len(produced) == len(expected) > 0
    for a, b in zip(produced, expected, strict=True):
        assert all(_same(a[c], b[c]) for c in cols), (a, b)


def test_v2_logs_build_all_tables(tmp_path) -> None:
    sys.path.insert(0, str(Path(__file__).parents[1] / "pipeline"))
    import golden_support as g

    g.run_golden(tmp_path, "sync", n_iterations=24)
    path = next(tmp_path.rglob("run.jsonl"))
    ref = lt.RunRef("golden__seed123", "pipeline_12", 123, path)
    ev = lt.load_events(path)
    imm = list(lt.immediate_rows(ref, ev))
    assert imm and {r["channel"] for r in imm} == {"dr"}  # sync: DR and BG credit as "immediate"
    assert all(r["shadow"] is False for r in imm)
    assert all(r["p_draw_k"] is not None for r in imm)
    de = list(lt.deferred_rows(ref, ev))
    assert de and any(r["tag_iteration"] is not None and r["n_routes"] for r in de)
    ws = list(lt.wheel_state_rows(ref, ev))
    assert {r["wheel"] for r in ws} == set(lt.WHEEL_NAMES.values())


def test_v1_replay_matches_logged_immediate_rewards_on_golden_run(tmp_path) -> None:
    """The cost replay reproduces the rewards the v2 pipeline logged for the same run.

    The one exception is a synchronous SC/SP stage: its candidate overwrites ``_last_cost``
    without an ``spsc_apply`` event, so the replay is exact only for the asynchronous
    SC/SP of the thesis campaign.
    """
    sys.path.insert(0, str(Path(__file__).parents[1] / "pipeline"))
    import golden_support as g

    g.run_golden(tmp_path, "async", n_iterations=24)
    path = next(tmp_path.rglob("run.jsonl"))
    ref = lt.RunRef("golden__seed123", "pipeline_12", 123, path)
    ev = lt.load_events(path)
    logged = {(r["credited_iteration"], r["channel"]): r["reward"]
              for r in lt.immediate_rows(ref, ev)}
    sync_spsc = {e["iteration"] for e in ev
                 if e.get("type") == "phase_done" and e.get("phase_name") == "standard_ails"}
    replayed, _ = lt.replay_v1_credits([e for e in ev if e.get("type") != "haos_credit"])
    assert len(replayed) > 10
    for r in replayed:
        key = (r["credited_iteration"], r["channel"])
        if logged[key] != r["reward"]:
            assert r["credited_iteration"] in sync_spsc, key
