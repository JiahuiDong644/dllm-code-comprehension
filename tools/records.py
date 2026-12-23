"""Inspect, join and verify the per-execution JSON files without a model or a network."""
import argparse
import csv
import gzip
import hashlib
import itertools
import json
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from metrics.common import DATA, OBS, ROOT, read, require
from metrics.qa import FIELDS, question_id

RESULTS = ROOT / "results"
SHORT = ("cs", "cmg")


def load(relative):
    path = (ROOT / relative).resolve()
    require(path.is_relative_to(ROOT) and path.suffix == ".json", "Invalid JSON path")
    return json.loads(path.read_bytes())


def digest(s):
    return hashlib.sha256(s.encode("utf8")).hexdigest()


@lru_cache(maxsize=12)
def inputs(path):
    data = load(path)["samples"]
    items = {item["sample_id"]: item for item in data}
    require(len(items) == len(data), "Repeated input ID " + path)
    return items


def joined(record, sample_id=None):
    """Yield the actual input, reference, model prediction and scores for every occurrence."""
    for item in record["samples"]:
        sid = item["sample_id"]
        if sample_id is not None and sample_id != sid:
            continue
        src = inputs(record["dataset"].replace("{sample_id}", sid))[sid]
        require(src["reference"] == item.get("reference", src["reference"]), "Reference changed " + sid)
        yield {**src, **item}


def index():
    return read(RESULTS / "json_index.csv")


def parameter_corrections():
    rows = read(DATA / "parameter_corrections.csv")
    require(len({(r["run_id"], r["parameter"]) for r in rows}) == len(rows),
            "Repeated parameter correction")
    groups = defaultdict(list)
    for row in rows:
        groups[row["run_id"]].append(row)
    return groups


def check_parameter_provenance(record, meta, corrections):
    if not corrections:
        require("archived_parameters" not in record and "parameter_provenance" not in record,
                "Unregistered parameter correction " + meta["run_id"])
        return
    original = record["archived_parameters"]
    current = record["parameters"]
    require(set(original) == set(current), "Parameter keys changed " + meta["run_id"])
    corrected = {r["parameter"] for r in corrections}
    require(all(current[k] == original[k] for k in current if k not in corrected),
            "Undocumented parameter change " + meta["run_id"])
    payload = json.dumps(record["samples"], ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False)
    provenance = record["parameter_provenance"]
    require(provenance["basis"] == "author_confirmation" and
            provenance["correction_manifest"] == "datasets/parameter_corrections.csv",
            "Unknown correction authority " + meta["run_id"])
    for row in corrections:
        k = row["parameter"]
        require(row["basis"] == "author_confirmation" and
                row["source_raw_sha256"] == meta["raw_sha256"] and
                str(original[k]) == row["archived_value"] and
                str(current[k]) == row["reported_value"] and
                str(current[k]) == meta[k] and digest(payload) == row["samples_sha256"],
                "Correction provenance mismatch " + meta["run_id"])


def get_run(run_id):
    hits = [r for r in index() if r["run_id"] == str(run_id)]
    require(len(hits) == 1 and run_id, f"Unknown run ID {run_id}")
    return load(hits[0]["path"])


def check_inputs():
    for task in SHORT:
        for lang in ("java", "python"):
            items = inputs(f"datasets/{task}/{lang}.json")
            manifest = read(DATA / task / (lang + ".csv"))
            require(list(items) == [r["sample_id"] for r in manifest], "Short input order changed")
            for r in manifest:
                x = items[r["sample_id"]]
                require(digest(x["input"]) == r["input_sha256"] and
                        digest(x["reference"]) == r["reference_sha256"] and
                        x["source_id"] == r["source_id"], "Input changed " + r["sample_id"])
    for r in read(DATA / "efficiency/functions.csv"):
        require(digest(inputs("datasets/cs/python.json")[r["sample_id"]]["input"]) == r["input_sha256"],
                "Efficiency subset mismatch")
    masked = {(r["task"], r["sample_id"]): r for r in read(DATA / "text_redactions.csv")}
    for task, name, key, rh in [("cusa", "instances", "sample_id", "answer_sha256"),
                                ("readme", "repositories", "revision", "reference_sha256")]:
        data = read(DATA / task / (name + ".csv"))
        for r in data:
            sid = r[key]
            x = inputs(f"datasets/{task}/text/{sid}.json")[sid]
            target = r["input_sha256"]
            if x.get("input_redacted"):
                info = masked.pop((task, sid))
                require(info["original_input_sha256"] == x["original_input_sha256"] == target and
                        info["released_input_sha256"] == x["released_input_sha256"] and
                        "[REDACTED]" in x["input"], "Redaction record mismatch " + sid)
                target = info["released_input_sha256"]
            require(x["bucket"] == r["bucket"] and digest(x["input"]) == target and
                    digest(x["reference"]) == r[rh], "Long input changed " + sid)
    require(not masked, "Unused redaction record")
    questions = inputs("datasets/swe_qa_pro/questions.json")
    require(len(questions) == 260, "Question coverage")
    for r in read(DATA / "swe_qa_pro/questions.csv"):
        x = questions[r["question_id"]]
        uid = question_id(dict(repo=x["project"], commit_id=x["revision"], question=x["input"]))
        require(uid == r["question_id"] and digest(x["input"]) == r["question_sha256"] and
                digest(x["reference"]) == r["reference_sha256"], "Question mismatch " + uid)


def read_record(entry):
    rec = load(entry["path"])
    require(len(rec["samples"]) == int(entry["rows"]) and
            rec["rq"] == entry["rq"].split() and all(entry[k] == rec.get(k, "") for k in
                ("run_id", "model", "task", "execution", "setting", "language")),
            "Index mismatch " + entry["path"])
    return rec


def check_short(entries):
    runs = {r["run_id"]: r for r in read(DATA / "runs.csv")}
    corrections = parameter_corrections()
    summaries = {r["run_id"]: r for r in read(RESULTS / "run_metrics.csv")}
    by_id = {r["run_id"]: r for r in entries}
    require(set(by_id) == set(runs) and len(entries) == len(runs), "Run coverage")
    seen = set()
    count = 0
    for task, lang in itertools.product(SHORT, ("java", "python")):
        datafile = f"datasets/{task}/{lang}.json"
        refs = inputs(datafile)
        with gzip.open(OBS / f"{task}_{lang}.csv.gz", "rt", encoding="utf8", newline="") as f:
            for rid, block in itertools.groupby(csv.DictReader(f), key=lambda row: row["run_id"]):
                require(rid not in seen, "Duplicate run " + rid)
                seen.add(rid)
                result = read_record(by_id[rid])
                meta = runs[rid]
                check_parameter_provenance(result, meta, corrections.get(rid, []))
                require(result["dataset"] == datafile and result["model"] == meta["model"] and
                        result["task"] == task and result["language"] == lang and
                        result["analyses"] == [k for k in ("table4", "sweep", "table6") if meta[k] == "1"]
                        and int(meta["rows"]) == len(result["samples"]), "Run metadata " + rid)
                for k, val in result["parameters"].items():
                    expected = meta[k] or None
                    if expected and k != "remasking":
                        expected = float(expected)
                    require(val == expected, f"Run {rid} parameter {k}")
                for k in ("bleu", "rouge_l"):
                    require(result["mean"][k] == float(summaries[rid][k]), "Run mean " + rid)
                for x, row in zip(result["samples"], block, strict=True):
                    sid = row["sample_id"]
                    require(x["sample_id"] == sid and x["occurrence"] == int(row["occurrence"]) and
                            x["status"] == row["status"] and isinstance(x["prediction"], str) and
                            x["reference"] == refs[sid]["reference"] and
                            x["bleu"] == float(row["bleu"]) and x["rouge_l"] == float(row["rouge_l"]),
                            f"Observation mismatch {rid}/{sid}")
                    count += 1
    require(seen == set(runs), "Missing run")
    require(set(corrections) <= seen, "Correction refers to a missing run")
    return count


def check_long(entries):
    # Keep a separate occurrence for repeated efficiency measurements.
    expected = defaultdict(list)
    for task in ("efficiency", "cusa", "readme", "swe_qa_pro"):
        for r in read(OBS / (task + ".csv")):
            if task == "efficiency":
                label = "cache_" + r["cache"] if r["cache"] else r["setting"]
                key = (task, r["model"], label, r["sample_id"])
                cols = "input_tokens output_tokens seconds tflops estimator in_figure".split()
            elif task == "cusa":
                key = (task, r["model"], r["version"], r["sample_id"])
                cols = ["bucket", "status", "bleu", "rouge_l"]
            elif task == "readme":
                key = (task, r["model_run"], r["bucket"], r["revision"])
                cols = [k for k in r if k not in ("model_run", "bucket", "revision")]
            else:
                key = (task, "mercury-2", r["mode"], r["question_id"])
                cols = FIELDS
            expected[key].append({k: r[k] for k in cols})
    pairs = {r["question_id"]: r["status"] == "paired" for r in read(RESULTS / "rq5/pairs.csv")}
    seen = Counter()
    count = 0
    for row in entries:
        obj = read_record(row)
        for item in joined(obj):
            key = (obj["task"], obj["model"], obj["setting"], item["sample_id"])
            n = seen[key]
            require(n < len(expected[key]), f"Unexpected row {key}")
            require(item.get("occurrence", 1) == n + 1, f"Occurrence mismatch {key}")
            for k, value in expected[key][n].items():
                target = value if k in ("estimator", "status", "bucket") else float(value) if value else None
                require(target == item[k], f"Metric mismatch {key}, {k}")
            if key[0] == "efficiency":
                rate = item["output_tokens"] / item["seconds"] if item["in_figure"] else None
                require(item["tokens_per_second"] == rate, f"Rate mismatch {key}")
            if key[0] == "swe_qa_pro":
                require(item["paired"] == pairs[key[-1]], f"Pairing mismatch {key}")
            if item.get("status") in ("missing_zero", "uncovered"):
                require(item["prediction"] is None, f"Unexpected prediction {key}")
            else:
                require(isinstance(item["prediction"], str), f"Missing prediction {key}")
            count += 1
            seen[key] += 1
    require(all(seen[k] == len(v) for k, v in expected.items()), "Incomplete long-task JSON")
    return count


def check():
    items = index()
    files = {p.relative_to(ROOT).as_posix() for p in RESULTS.glob("rq*/json/**/*.json")}
    require(len(items) == len(files) and files == {x["path"] for x in items}, "JSON index coverage")
    check_inputs()
    n = check_short([x for x in items if x["task"] in SHORT])
    m = check_long([x for x in items if x["task"] not in SHORT])
    print(f"Verified {len(files):,} JSON files and {n+m:,} observation rows against the manifests and CSVs.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--run", help="Short-task run ID, for example 2327")
    mode.add_argument("--file", help="Result JSON path relative to the repository root")
    parser.add_argument("--sample", help="Filter by sample ID, revision or question ID")
    parser.add_argument("--out", type=Path, help="Write a new JSON file with joined samples")
    args = parser.parse_args()
    if args.check:
        check()
        return
    if args.run:
        doc = get_run(args.run)
    else:
        name = Path(args.file).as_posix()
        require(name in {r["path"] for r in index()}, "Choose a path listed in results/json_index.csv")
        doc = load(name)
    doc["samples"] = list(joined(doc, args.sample))
    require(doc["samples"], "No matching sample")
    text = json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf8", newline="\n") as out:
            out.write(text)
    else:
        sys.stdout.reconfigure(encoding="utf8")
        sys.stdout.write(text)


if __name__ == "__main__":
    main()

