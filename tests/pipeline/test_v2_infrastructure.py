"""HAOS v2 infrastructure: stage dispatch, config validation, log fields."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import golden_support as g  # noqa: E402


def _events(out: Path) -> list[dict]:
    path = next(out.rglob("run.jsonl"))
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


class _Counter:
    def __init__(self, fn) -> None:
        self.fn, self.n = fn, 0

    def __call__(self, *a, **k):
        self.n += 1
        return self.fn(*a, **k)


@pytest.mark.parametrize("bg_mode", ["sync", "async"])
@pytest.mark.parametrize(
    ("stage", "std", "bg_improve", "bg_perturb"),
    [("bg_ails", 0, 1, 1), ("standard_ails", 1, 0, 0), ("blind_perturb", 0, 1, 0)],
)
def test_stage_dispatch(tmp_path, bg_mode, stage, std, bg_improve, bg_perturb) -> None:
    """The stage switch routes the post-DR improvement to the right AILS-II entry point.

    In async mode the stage runs inside the background controller, which the test
    replaces by an in-process fake, so only the sync path calls the mocked functions.
    The async case checks that the stage reaches the controller launch.
    """
    c_std, c_imp, c_per = _Counter(g._fake_std), _Counter(g._fake_improve), _Counter(g._fake_perturb)
    launched: list[str] = []
    orig_launch = g.FakeBgCtrl.launch

    def spy_launch(self, **kw):
        launched.append(kw.get("stage"))
        return orig_launch(self, **kw)

    def fake_blind(instance, solution, partition, **kw):
        del partition, kw
        return solution, [], []

    c_blind = _Counter(fake_blind)
    with (
        patch.object(g, "_fake_std", c_std),
        patch.object(g, "_fake_improve", c_imp),
        patch.object(g, "_fake_perturb", c_per),
        patch.object(g.FakeBgCtrl, "launch", spy_launch),
        patch("drispi.pipeline.pipeline.run_blind_perturb", c_blind),
    ):
        g.run_golden(tmp_path, bg_mode, n_iterations=12, improvement_stage=stage)
    if bg_mode == "sync":
        assert c_imp.n > 0 if bg_improve else c_imp.n == 0
        assert c_per.n > 0 if bg_perturb else c_per.n == 0
        if stage == "blind_perturb":
            assert c_blind.n > 0
        # the final SC/SP phase also calls standard AILS-II, on a few iterations only
        assert (c_std.n >= 12) == bool(std)
    else:
        assert launched and set(launched) == {stage}
    init = next(e for e in _events(tmp_path) if e["type"] == "init")
    assert init["improvement_stage"] == stage


@pytest.mark.parametrize(
    "override",
    [
        {"controller_mode": "bandit"},
        {"improvement_stage": "nothing"},
        {"haos_rule": "v9"},
        {"seed_scheme": "salted"},
    ],
)
def test_invalid_switch_values_raise(tmp_path, override) -> None:
    with pytest.raises(ValueError):
        g.run_golden(tmp_path, "sync", n_iterations=1, **override)


def test_legacy_switches_are_the_defaults() -> None:
    cfg = g.golden_config(Path("."), "sync")
    assert (cfg.controller_mode, cfg.haos_rule, cfg.improvement_stage, cfg.seed_scheme) == (
        "haos", "v1", "bg_ails", "legacy")
    assert cfg.seed_include_arm is False


@pytest.mark.parametrize("mode", ["haos", "random", "fixed"])
def test_run_log_carries_draw_records_and_credits(tmp_path, mode) -> None:
    g.run_golden(tmp_path, "async", n_iterations=18, controller_mode=mode)
    ev = _events(tmp_path)
    init = next(e for e in ev if e["type"] == "init")
    assert init["controller_mode"] == mode
    for key in ("instance_id", "run_seed", "sub_seeds", "n", "K", "theta_fix", "git_commit"):
        assert key in init
    rolls = [e for e in ev if e["type"] == "haos_roll" and "levels" not in e]
    assert rolls and all(r["mode"] == mode for r in rolls if "mode" in r)
    first = rolls[0]
    assert {"draw_probs", "k_rolled", "k_applied", "coerced", "clipped"} <= set(first)
    credits = [e for e in ev if e["type"] == "haos_credit"]
    assert credits, "haos_credit events must be logged"
    chans = {c["channel"] for c in credits}
    assert {"dr", "bg"} <= chans
    for c in credits:
        assert c["shadow"] == (mode != "haos")
        assert c["per_wheel"] and all("weight_before" in w for w in c["per_wheel"])


def test_deferred_summary_matches_logged_credit(tmp_path) -> None:
    g.run_golden(tmp_path, "sync", n_iterations=24)
    deferred = [e for e in _events(tmp_path) if e["type"] == "haos_credit"
                and e["channel"] == "deferred"]
    assert deferred, "the golden sync run has SC/SP events"
    seen = False
    for e in deferred:
        part = e["parts"][0]
        n_tag = sum(t["n_routes"] for t in part["deferred_tags"])
        assert part["n_selected_routes"] == n_tag + part["n_untagged"] + part["n_improvement_routes"]
        assert part["event_reward"] == part["reward"] == e["reward"]
        shares = [t["pool_share"] for t in part["deferred_tags"] if t["pool_share"] is not None]
        assert sum(shares) <= 1.0 + 1e-9
        assert all(t["n_customers"] >= t["n_routes"] for t in part["deferred_tags"])
        its = [t["tag_iteration"] for t in part["deferred_tags"]]
        assert its == sorted(its)
        seen = seen or bool(its)
    assert seen, "at least one event must carry tagged routes"


@pytest.mark.parametrize("mode", ["random", "fixed"])
def test_shadow_haos_is_credited_but_does_not_drive_draws(tmp_path, mode) -> None:
    run = g.normalize(g.run_golden(tmp_path / mode, "sync", n_iterations=16, controller_mode=mode))
    base = g.normalize(g.run_golden(tmp_path / "haos", "sync", n_iterations=16))
    raw = [w for lv in run["final_state"].values() for w in lv["raw_weights"]]
    assert any(w > 10.0 for w in raw), "credits must reach the shadow weights"
    assert run["rolls"] != base["rolls"]
    if mode == "fixed":
        post = [r for r in run["rolls"] if "levels" not in r or r["levels"] is None]
        arms = {(r["k"], r["lambda_demand"], r["solver"]) for r in post}
        assert len(arms) <= 3  # theta_fix, up to clipping of k
