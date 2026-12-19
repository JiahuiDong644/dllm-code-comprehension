"""Verify a local candidate set of exact short-task inputs. No references or outputs needed."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import ZipFile, Path as ArchivePath

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from metrics.common import DATA, read, require


def verify(folder):
    total = 0
    for task in ("cs", "cmg"):
        for language in ("java", "python"):
            name = f"{task}_{language}.jsonl"
            index = read(DATA / task / f"{language}.csv")
            candidate = [json.loads(line) for line in (folder / name).read_bytes().split(b"\n") if line.strip()]
            require(len(candidate) == len(index) == 400, f"{name}: expected 400 inputs")
            for row, record in zip(index, candidate):
                require(row["sample_id"] == record["sample_id"], f"Wrong order at {row['sample_id']}")
                actual = sha256(record["perturbed_code"].encode("utf-8")).hexdigest()
                require(row["input_sha256"] == actual, f"Text differs at {row['sample_id']}")
            print(f"{name}: {len(index)} inputs match")
            total += len(index)
    return total


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="Directory or ZIP with four sample_id/perturbed_code JSONL files")
    args = parser.parse_args()
    if args.path.is_dir():
        verify(args.path)
    else:
        with ZipFile(args.path) as archive:
            verify(ArchivePath(archive))
