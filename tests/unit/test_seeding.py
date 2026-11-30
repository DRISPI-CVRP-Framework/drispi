"""Per-run seed derivation (C9)."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from drispi.utils.seeding import master_rng, run_seed


def test_run_seed_is_stable_across_processes() -> None:
    code = "from drispi.utils.seeding import run_seed; print(run_seed('X-n101-k25', 11))"
    outs = {
        subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                       env={"PYTHONHASHSEED": str(s), "PATH": ""} | _env()).stdout.strip()
        for s in (0, 1, 12345)
    }
    assert outs == {str(run_seed("X-n101-k25", 11))}


def _env() -> dict[str, str]:
    import os

    return {k: v for k, v in os.environ.items() if k not in ("PYTHONHASHSEED",)}


def test_run_seed_separates_instances_seeds_and_arms() -> None:
    a = run_seed("A", 1)
    assert a != run_seed("B", 1) and a != run_seed("A", 2)
    assert run_seed("A", 1, "random") != run_seed("A", 1, "haos") != a
    assert run_seed("A", 1, None) == run_seed("A", 1, "") == a
    assert 0 <= a < 2**64


def test_master_rng_legacy_matches_default_rng() -> None:
    g, s = master_rng("legacy", 42, instance_id="A")
    assert s == 42
    assert g.random() == np.random.default_rng(42).random()


def test_master_rng_instance_hash_depends_on_arm_only_when_asked() -> None:
    g1, s1 = master_rng("instance_hash", 3, instance_id="A", arm="x", include_arm=False)
    g2, s2 = master_rng("instance_hash", 3, instance_id="A", arm="y", include_arm=False)
    g3, s3 = master_rng("instance_hash", 3, instance_id="A", arm="y", include_arm=True)
    assert s1 == s2 != s3
    assert g1.random() == g2.random()
    assert g3.random() != g1.random()


def test_master_rng_rejects_unknown_scheme() -> None:
    with pytest.raises(ValueError):
        master_rng("salted", 1, instance_id="A")
