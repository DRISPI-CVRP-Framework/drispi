"""Stable per-run seed derivation (HAOS v2, C9).

``run_seed`` maps an instance id and a seed index to an integer that is the
same in every process and on every machine. Python's built-in ``hash()`` of a
string is salted per process and must not be used for this.
"""

from __future__ import annotations

import hashlib

import numpy as np


def run_seed(instance_id: str, seed_index: int, arm: str | None = None) -> int:
    """First eight bytes of SHA-256 of ``"<instance>|<seed>[|<arm>]"`` as an int.

    ``arm`` is appended only when given. Leaving it out lets two arms share
    uniform variates (common random numbers).
    """
    text = f"{instance_id}|{int(seed_index)}"
    if arm:
        text += f"|{arm}"
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def master_rng(
    seed_scheme: str,
    seed: int,
    *,
    instance_id: str,
    arm: str | None = None,
    include_arm: bool = False,
) -> tuple[np.random.Generator, int]:
    """Return ``(generator, master_seed)`` for the configured scheme.

    ``legacy`` keeps ``default_rng(seed)`` (the thesis behaviour).
    ``instance_hash`` seeds a ``SeedSequence`` from :func:`run_seed`.
    """
    scheme = (seed_scheme or "legacy").strip().lower()
    if scheme == "legacy":
        return np.random.default_rng(int(seed)), int(seed)
    if scheme == "instance_hash":
        s = run_seed(instance_id, int(seed), arm if include_arm else None)
        return np.random.default_rng(np.random.SeedSequence(s)), s
    raise ValueError(f"Invalid seed_scheme: {seed_scheme!r}")
