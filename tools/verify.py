"""Verify the released data and scripts, with no optional dependencies."""
import hashlib
from pathlib import Path
import sys
import warnings

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from metrics.common import DATA, ROOT, read, require


def verify():
    entries = (ROOT / "SHA256SUMS").read_text(encoding="utf8").splitlines()
    paths = set()
    for row in entries:
        expected, rel = row.split("  ", 1)
        p = (ROOT / rel).resolve()
        require(p.is_relative_to(ROOT) and rel not in paths, f"Invalid path: {rel}")
        require(p.is_file(), f"Missing: {rel}")
        require(hashlib.sha256(p.read_bytes()).hexdigest() == expected, f"Checksum mismatch: {rel}")
        paths.add(rel)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        for rel in paths:
            if rel.endswith(".py"):
                compile((ROOT / rel).read_bytes(), rel, "exec")
    for item in read(ROOT / "models/index.csv"):
        require(item["entry_point"] in paths, "Missing generation script")
    ids = {r["run_id"] for r in read(DATA / "runs.csv")}
    require(ids == {r["run_id"] for r in read(ROOT / "results/run_metrics.csv")}, "Run inventory mismatch")
    for row in read(ROOT / "results/rq1/table04_quality.csv"):
        require(set(row["run_ids"].split()) <= ids, "Unknown RQ1 run ID")
    for row in read(ROOT / "results/rq2/table06_remasking.csv"):
        for col in ["entropy_ids", "random_ids"]:
            require(set(row[col].split()) <= ids, "Unknown RQ2 run ID")
    print(f"Verified {len(paths)} checksums, {len(ids)} run IDs and all indexed model paths.")


if __name__ == "__main__":
    verify()
