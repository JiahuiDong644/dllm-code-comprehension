"""Verify inputs and optionally rescore short tasks from repository JSON or a separate text bundle."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import sys
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from metrics.common import DATA, OBS, ROOT, read, require
from metrics.qa import question_id


def digest(value):
    return hashlib.sha256(value.encode("utf8")).hexdigest()


class Texts:
    def __init__(self, location):
        if location.is_dir():
            self.base = location
            self.archive = None
        else:
            self.archive = zipfile.ZipFile(location)
            self.base = zipfile.Path(self.archive) / "local_data"

    def raw(self, name):
        return (self.base / name).read_bytes()

    def jsonl(self, name):
        return [json.loads(line) for line in self.raw(name).split(b"\n") if line.strip()]

    def close(self):
        if self.archive:
            self.archive.close()


def short_inputs(bundle):
    refs = {}
    for task in ("cs", "cmg"):
        for lang in ("java", "python"):
            stem = "codesum" if task == "cs" else "commitmsg"
            records = bundle.jsonl(f"inputs/{stem}_{lang}_sample.jsonl")
            index = read(DATA / task / (lang + ".csv"))
            require(len(records) == len(index) == 400, "Short input count mismatch")
            for row, sample in zip(index, records):
                reference = " ".join(sample["docstring_tokens"]) if task == "cs" else sample["msg"]
                source = sample["url"] if task == "cs" else str(sample["diff_id"])
                require(row["source_id"] == source.strip() and
                        row["input_sha256"] == digest(sample["perturbed_code"]) and
                        row["reference_sha256"] == digest(reference), "Input differs: " + row["sample_id"])
                refs[row["sample_id"]] = reference
    return refs


def other_inputs(bundle):
    for task, index_name, key, field, ref, refhash in [
        ("cusa", "instances", "sample_id", "prompt", "ans", "answer_sha256"),
        ("readme", "repositories", "revision", "repo_content", "repo_readme", "reference_sha256"),
    ]:
        index = {r[key]: r for r in read(DATA / task / (index_name + ".csv"))}
        seen = set()
        for bucket in sorted({item["bucket"] for item in index.values()}):
            for sample in json.loads(bundle.raw(f"inputs/{task}/{bucket}.json")):
                sid = str(sample["id"]) if task == "cusa" else sample["repo_commit"].strip().split("@")[-1]
                row = index[sid]
                require(sid not in seen and bucket == row["bucket"] and
                        digest(sample[field]) == row["input_sha256"] and
                        digest(sample[ref]) == row[refhash], f"Changed {task} sample {sid}")
                seen.add(sid)
        require(seen == set(index), "Coverage mismatch for " + task)
    questions = {r["question_id"]: r for r in read(DATA / "swe_qa_pro/questions.csv")}
    scores = {(r["question_id"], r["mode"]): r for r in read(OBS / "swe_qa_pro.csv")}
    seen = set()
    for suffix, mode in [("direct", "direct"), ("agent.final", "agent")]:
        for record in bundle.jsonl(f"swe_qa_pro/mercury-2.{suffix}.scored.jsonl"):
            k = question_id(record)
            row = scores[k, mode]
            require((k, mode) not in seen and record["answer_source"] == mode and
                    digest(record["reference_answer"]) == questions[k]["reference_sha256"] and
                    all(int(v) == record[f] for f, v in row.items() if f not in ("question_id", "mode")),
                    "RQ5 record mismatch: " + k)
            seen.add((k, mode))
    require(seen == set(scores), "Incomplete RQ5 coverage")


def rescore(bundle, refs, requested):
    from importlib.metadata import version
    from metrics.text import score
    require(version("rouge") == "1.0.1", "Install rouge==1.0.1")
    runs = {r["run_id"]: r for r in read(DATA / "runs.csv")}
    summaries = {r["run_id"]: r for r in read(ROOT / "results/run_metrics.csv")}
    ids = list(runs) if requested == ["all"] else requested
    for rid in ids:
        require(rid in runs, "Unknown run ID " + rid)
        predictions = bundle.jsonl(f"predictions/{rid}.jsonl")
        run = runs[rid]
        require(len(predictions) == int(run["rows"]), "Incorrect row count")
        counts = Counter(p["sample_id"] for p in predictions)
        require(len(counts) == int(run["distinct_ids"]), "Incorrect distinct ID count")
        vals = [score(run["task"], refs[p["sample_id"]], p["generated_msg"].strip())
                for p in predictions]
        b, r = map(mean, zip(*vals))
        require(all(math.isclose(v, float(summaries[rid][k]), abs_tol=2e-9)
                    for k, v in (("bleu", b), ("rouge_l", r))), "Score mismatch " + rid)
        print(f"{rid}  n={len(vals)}  BLEU={b:.6f}  ROUGE-L={r:.6f}")


def rescore_json(requested):
    from importlib.metadata import version
    from metrics.text import score
    from tools.records import index, joined, read_record
    require(version("rouge") == "1.0.1", "Install rouge==1.0.1")
    runs = {r["run_id"]: r for r in index() if r["run_id"]}
    ids = list(runs) if requested == ["all"] else requested
    for rid in ids:
        require(rid in runs, "Unknown run ID " + rid)
        doc = read_record(runs[rid])
        values = []
        for row in joined(doc):
            result = score(doc["task"].upper(), row["reference"], row["prediction"].strip())
            for field, calculated in zip(("bleu", "rouge_l"), result):
                require(math.isclose(row[field], calculated, abs_tol=2e-9),
                        f"Score mismatch {rid}/{row['sample_id']}/{row['occurrence']} {field}")
            values.append(result)
        b, r = map(mean, zip(*values))
        require(math.isclose(b, doc["mean"]["bleu"], abs_tol=2e-9) and
                math.isclose(r, doc["mean"]["rouge_l"], abs_tol=2e-9), "Mean mismatch " + rid)
        print(f"{rid}  n={len(values)}  BLEU={b:.6f}  ROUGE-L={r:.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Optional text ZIP or extracted local_data directory")
    parser.add_argument("--runs", nargs="+", help="Run IDs, or all. Omit to check inputs only.")
    args = parser.parse_args()
    if args.data is None:
        from tools.records import check_inputs
        check_inputs()
        print("Verified repository inputs and references, including documented redactions.")
        if args.runs:
            rescore_json(args.runs)
        return
    bundle = Texts(args.data)
    try:
        refs = short_inputs(bundle)
        other_inputs(bundle)
        print("Checked 1,600 CS/CMG inputs, 257 CUSA inputs, 119 README inputs and 519 RQ5 scores.")
        if args.runs:
            rescore(bundle, refs, args.runs)
    finally:
        bundle.close()


if __name__ == "__main__":
    main()
