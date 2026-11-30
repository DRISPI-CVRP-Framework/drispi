"""Legacy switch values must reproduce the pre-refactor HAOS v1 behaviour."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import golden_support as g  # noqa: E402


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_v1_golden(mode: str, tmp_path: Path) -> None:
    expected = json.loads((g.GOLDEN_DIR / f"haos_v1_{mode}.json").read_text())
    actual = g.normalize(g.run_golden(tmp_path, mode))
    assert actual["rolls"] == expected["rolls"]
    assert actual["bg_apply"] == expected["bg_apply"]
    assert actual["final_state"] == expected["final_state"]
    assert actual["best_cost"] == expected["best_cost"]
    assert actual["last_cost"] == expected["last_cost"]
