"""Shared, standard-library readers and deterministic table writers."""
import csv
import math
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
OBS = ROOT / "results" / "observations"
DATA = ROOT / "datasets"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write(target, relative, header, rows):
    columns = header.split()
    path = target / relative
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(columns)
        for row in rows:
            require(len(row) == len(columns), f"Bad row in {relative}")
            writer.writerow([f"{v:.9f}" if isinstance(v, float) else v for v in row])


def stats(seq):
    vals = list(seq)
    require(vals and all(map(math.isfinite, vals)), "Missing or non-finite values")
    return mean(vals), stdev(vals) if len(vals) > 1 else None


def bucket_order(label):
    if label.startswith("under"):
        return 0
    return int(label.split("k")[0]) + (0.5 if "plus" in label else 0)
