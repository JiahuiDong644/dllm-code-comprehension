"""Offline replication. --check compares fresh tables with the versioned artifacts."""
import argparse
import csv
import math
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from metrics import long, qa, short
from metrics.common import require


def same(a, b):
    if a == b:
        return True
    try:
        return math.isclose(float(a), float(b), abs_tol=2e-9, rel_tol=1e-10)
    except ValueError:
        return False


def compare(path, other):
    require(other.exists(), f"Missing {other}")
    with path.open(encoding="utf8", newline="") as a, other.open(encoding="utf8", newline="") as b:
        left, right = list(csv.reader(a)), list(csv.reader(b))
    require(len(left) == len(right), f"Row count changed in {path.name}")
    for num, (x, y) in enumerate(zip(left, right), 1):
        require(len(x) == len(y) and all(same(i, j) for i, j in zip(x, y)),
                f"Difference in {path.name} at row {num}")


def build(out, scope, check):
    for group, module in (("short", short), ("long", long), ("qa", qa)):
        if scope in (group, "all"):
            module.build(out)
            print(group, "complete", flush=True)
    paths = sorted(out.rglob("*.csv"))
    if check:
        for path in paths:
            compare(path, ROOT / "results" / path.relative_to(out))
        print(len(paths), "tables match the checked-in results.")
    else:
        print(len(paths), "tables written to", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=("all", "short", "long", "qa"), default="all")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check", action="store_true")
    action.add_argument("--out", type=Path)
    options = parser.parse_args()
    if options.out:
        options.out.mkdir(exist_ok=False, parents=True)
        build(options.out, options.scope, False)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            build(Path(tmp), options.scope, True)
