"""Deterministic mocked-pipeline runs used to pin HAOS v1 behaviour.

The golden files in ``tests/pipeline/golden`` were captured from the code
before the controller refactor. ``run_golden`` must keep reproducing them for
the legacy switch values (haos rule v1, legacy seeds, BG-AILS stage).
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

from drispi.core.instance import CVRPInstance
from drispi.core.solution import Route as SolutionRoute
from drispi.pipeline.bg_ails_async import BgAilsResult
from drispi.pipeline.config import DRISPIConfig
from drispi.pipeline.pipeline import DRISPIPipeline

GOLDEN_DIR = Path(__file__).parent / "golden"
N_ITERATIONS = 24


def make_instance() -> CVRPInstance:
    customer_ids = list(range(2, 14))
    coordinates: dict[int, tuple[float, float]] = {1: (0.0, 0.0)}
    demands: dict[int, int] = {1: 0}
    for i, cid in enumerate(customer_ids):
        coordinates[cid] = (float(i % 4), float(i // 4))
        demands[cid] = 10
    return CVRPInstance(
        name="pipeline_12",
        n_customers=12,
        capacity=40,
        depot=(0.0, 0.0),
        customers=customer_ids,
        coordinates=coordinates,
        demands=demands,
    )


def _shuffled_solution(customers: list[int], seed: int) -> list[list[int]]:
    rng = random.Random(seed)
    order = list(customers)
    rng.shuffle(order)
    sizes = rng.choice([[4, 4, 4], [3, 3, 3, 3], [4, 4, 2, 2], [2, 2, 2, 2, 2, 2]])
    out: list[list[int]] = []
    pos = 0
    for s in sizes:
        out.append(order[pos : pos + s])
        pos += s
    return out


def _fake_cluster_instance(instance, paradigm, method, k, routes=None, **kwargs):
    del paradigm, method, routes, kwargs
    customers = list(instance.customers)
    k = max(1, k)
    chunk = (len(customers) + k - 1) // k
    parts = [customers[i * chunk : (i + 1) * chunk] for i in range(k)]
    return [p for p in parts if p]


def _fake_cluster_routes(instance, partition, *args, **kwargs):
    del args, kwargs
    return [[[c] for c in group] for group in partition], 1


def _fake_perturb(instance, solution, *args, **kwargs):
    del args, kwargs
    return solution, [], np.ones(instance.n_customers, dtype=np.float64)


def _fake_improve(instance, perturbed, partition, initial_omega, **kwargs):
    del partition, initial_omega
    seqs = _shuffled_solution(list(instance.customers), int(kwargs["seed"]))
    return [SolutionRoute(customers=list(s), cost=instance.route_cost(s)) for s in seqs]


def _fake_sp_sc(pool, instance, manager, iteration, best, **kwargs):
    del pool, instance, manager, iteration, kwargs
    return [list(r) for r in best], False


def _fake_std(instance, solution, *args, **kwargs):
    del solution, args
    seqs = _shuffled_solution(list(instance.customers), int(kwargs["seed"]) + 7)
    return [SolutionRoute(customers=list(s), cost=instance.route_cost(s)) for s in seqs]


class FakeBgCtrl:
    """Single-slot in-process controller, results vary with the job seed."""

    def __init__(self, *, bg_cpus=None, xmx="4g", **_kw) -> None:
        self.instance: CVRPInstance | None = None
        self._slot: BgAilsResult | None = None
        self._next = 1

    @property
    def in_flight(self) -> bool:
        return self._slot is not None

    def start(self, instance: CVRPInstance) -> None:
        self.instance = instance

    def launch(self, **kw) -> int:
        assert self.instance is not None and self._slot is None
        seqs = _shuffled_solution(list(self.instance.customers), int(kw["seed"]))
        cost = float(sum(self.instance.route_cost(s) for s in seqs))
        before = float(sum(self.instance.route_cost(s) for s in kw["combined_seqs"]))
        self._slot = BgAilsResult(
            job_id=self._next,
            launch_iteration=kw["launch_iteration"],
            bg_seqs=seqs,
            bg_cost=cost,
            cost_before=before,
            perturbed_route_indices=[],
            op_tag=kw["op_tag"],
            reason="ok",
            perturb_wall_s=0.0,
            improve_wall_s=0.0,
            total_wall_s=0.0,
            ready_ts=time.time(),
            enqueue_ts=time.time(),
        )
        self._next += 1
        return self._slot.job_id

    def poll_result(self) -> BgAilsResult | None:
        r, self._slot = self._slot, None
        return r

    def wait_result(self, **_kw) -> BgAilsResult | None:
        return self.poll_result()

    def shutdown(self, *, discard: bool = False) -> None:
        self._slot = None


def golden_config(out: Path, bg_mode: str, **overrides: Any) -> DRISPIConfig:
    base: dict[str, Any] = dict(
        time_limit=1e9,
        max_no_improve=10_000,
        output_dir=out,
        decomp_k_min_routes_per_cluster=0,
        decomp_k_min_arm_spacing=1,
        haos_warmup=3,
        warmup_iterations=2,
        sp_interval=3,
        min_coverage=1,
        bg_ails_mode=bg_mode,
        seed=123,
    )
    if bg_mode == "async":
        base.update(cores_total=8, cores_dri=6, cores_bg=1, cores_sp=1)
    base.update(overrides)
    return DRISPIConfig(**base)


def run_golden(
    out: Path, bg_mode: str, n_iterations: int = N_ITERATIONS, **overrides: Any
) -> dict[str, Any]:
    instance = make_instance()
    cfg = golden_config(out, bg_mode, **overrides)
    with (
        patch("drispi.pipeline.pipeline.AsyncBgAilsController", FakeBgCtrl),
        patch("drispi.pipeline.pipeline.cluster_instance", side_effect=_fake_cluster_instance),
        patch(
            "drispi.pipeline.pipeline.solve_subclusters_parallel",
            side_effect=_fake_cluster_routes,
        ),
        patch("drispi.pipeline.pipeline.run_bg_ails_perturb", side_effect=_fake_perturb),
        patch("drispi.pipeline.pipeline.run_bg_ails_improve", side_effect=_fake_improve),
        patch("drispi.pipeline.pipeline.run_sp_sc", side_effect=_fake_sp_sc),
        patch("drispi.pipeline.pipeline.run_standard_improvement", side_effect=_fake_std),
    ):
        pipe = DRISPIPipeline(instance, cfg, bks_cost=None)
        pipe._start_time = time.perf_counter()
        for it in range(n_iterations):
            pipe._run_iteration(it)
    events = [
        json.loads(line)
        for line in (pipe.run_dir / "run.jsonl").read_text().splitlines()
        if line.strip()
    ]
    keep_roll = ("iteration", "k", "lambda_demand", "paradigm", "method", "solver",
                 "joint_prob", "is_spsc", "levels")
    rolls = [{k: e.get(k) for k in keep_roll} for e in events if e.get("type") == "haos_roll"]
    bg = [
        {k: e.get(k) for k in ("iteration", "adopted", "bg_cost", "haos_credited_iteration")}
        for e in events
        if e.get("type") == "bg_apply"
    ]
    return {
        "rolls": rolls,
        "bg_apply": bg,
        "final_state": pipe._haos.state_dict(),
        "best_cost": pipe._best_cost,
        "last_cost": pipe._last_cost,
    }


def normalize(obj: Any) -> Any:
    """Round-trip through JSON so tuples/floats compare like the stored file."""
    return json.loads(json.dumps(obj))
