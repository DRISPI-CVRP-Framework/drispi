"""Build the three derived HAOS tables from ``run.jsonl`` logs.

    python scripts/build_haos_tables.py --root data/results/lagrange_benchmark \
        --out /tmp/haos_tables
    python scripts/build_haos_tables.py --root data/results/lagrange_benchmark \
        --out /tmp/haos_tables --compare data/results

``--compare`` checks every v1 column of the produced tables against the
committed tables in that directory and exits non-zero on a mismatch (floats
within a relative tolerance of 1e-9).
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from drispi.haos import logtables as lt  # noqa: E402


def _write(path: Path, columns: list[str], rows) -> int:
    n = 0
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(columns)
        for r in rows:
            w.writerow([lt.fmt(r.get(c)) for c in columns])
            n += 1
    return n


def build(root: Path, out: Path) -> dict[str, int]:
    out.mkdir(parents=True, exist_ok=True)
    runs = lt.find_runs(root)
    if not runs:
        raise SystemExit(f"no run.jsonl found under {root}")
    cache: dict[str, list[dict]] = {}

    def events(ref):
        if ref.run_id not in cache:
            cache.clear()
            cache[ref.run_id] = lt.load_events(ref.path)
        return cache[ref.run_id]

    def gen(fn):
        for ref in runs:
            yield from fn(ref, events(ref))

    v2 = any(
        e.get("type") == "haos_credit" for e in lt.load_events(runs[0].path)
    )
    ws_cols = lt.WHEEL_STATE_COLUMNS + ["mode"]
    im_cols = lt.IMMEDIATE_COLUMNS + (lt.IMMEDIATE_V2_COLUMNS if v2 else [])
    de_cols = lt.DEFERRED_COLUMNS + (lt.DEFERRED_V2_COLUMNS if v2 else [])
    return {
        "haos_wheel_state.csv": _write(out / "haos_wheel_state.csv", ws_cols, gen(lt.wheel_state_rows)),
        "haos_immediate_credits.csv": _write(
            out / "haos_immediate_credits.csv", im_cols, gen(lt.immediate_rows)
        ),
        "haos_deferred_credits.csv": _write(
            out / "haos_deferred_credits.csv", de_cols, gen(lt.deferred_rows)
        ),
    }


def _same(a: str, b: str) -> bool:
    if a == b:
        return True
    try:
        x, y = float(a), float(b)
    except ValueError:
        return False
    return math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-12)


def compare(produced: Path, committed: Path) -> bool:
    ok = True
    for name, cols in (
        ("haos_wheel_state.csv", lt.WHEEL_STATE_COLUMNS),
        ("haos_immediate_credits.csv", lt.IMMEDIATE_COLUMNS),
        ("haos_deferred_credits.csv", lt.DEFERRED_COLUMNS),
    ):
        with (produced / name).open(encoding="utf-8") as fa, (committed / name).open(
            encoding="utf-8"
        ) as fb:
            ra, rb = list(csv.DictReader(fa)), list(csv.DictReader(fb))
        if len(ra) != len(rb):
            print(f"{name}: row count {len(ra)} != committed {len(rb)}")
            ok = False
        bad = 0
        first = None
        for i, (x, y) in enumerate(zip(ra, rb, strict=False)):
            for c in cols:
                if not _same(x[c], y[c]):
                    bad += 1
                    first = first or (i, c, x[c], y[c])
        print(f"{name}: {len(ra)} rows, {bad} cell mismatches" + (f", first {first}" if first else ""))
        ok = ok and bad == 0
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--compare", type=Path, default=None)
    args = ap.parse_args()
    counts = build(args.root, args.out)
    for k, v in counts.items():
        print(f"wrote {args.out / k}: {v} rows")
    if args.compare is not None:
        return 0 if compare(args.out, args.compare) else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
