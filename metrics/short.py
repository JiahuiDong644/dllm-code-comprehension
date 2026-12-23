"""RQ1 and RQ2. Read each execution once even where several analyses reuse it."""
import csv
import gzip
import itertools
import math
from collections import Counter, defaultdict
from statistics import mean

from .common import DATA, OBS, read, require, stats, write
from . import selection

CONFIG = ["max_new_tokens", "steps", "remasking", "temperature", "block_length"]
SCORES = "bleu bleu_sd rouge_l rouge_l_sd"
TRIAL = "task language model"


def reduce_run(run, rows, domain):
    values = []
    seen = Counter()
    states = Counter()
    for row in rows:
        key = row["sample_id"]
        require(key in domain, f"Unknown ID {key}")
        seen[key] += 1
        require(int(row["occurrence"]) == seen[key], "Invalid repeated ID ordinal")
        pair = float(row["bleu"]), float(row["rouge_l"])
        require(all(math.isfinite(v) and 0 <= v <= 100.000001 for v in pair), "Invalid score")
        state = row["status"]
        require(state in {"OK", "EMPTY", "GENERATION_TIMEOUT", "GENERATION_FAILED",
                          "GENERATION_ERROR", "API_ERROR"}, f"Unexpected status {state}")
        require(state == "OK" or pair == (0, 0), "Non-response with a nonzero score")
        states[state] += 1
        values.append((key, *pair))
    err = states["GENERATION_FAILED"] + states["GENERATION_ERROR"] + states["API_ERROR"]
    counts = [len(values), len(seen), len(values)-len(seen), len(domain)-len(seen),
              states["EMPTY"], err, states["GENERATION_TIMEOUT"]]
    fields = "rows distinct_ids duplicates missing empty failures timeouts".split()
    require(counts == [int(run[f]) for f in fields], "Coverage mismatch for " + run["run_id"])
    raw = tuple(mean(v[j] for v in values) for j in (1, 2))
    if counts[2]:
        by_id = defaultdict(list)
        for k, b, r in values:
            by_id[k].append((b, r))
        weighted = tuple(mean(mean(y[j] for y in group) for group in by_id.values())
                         for j in (0, 1))
    else:
        weighted = raw
    return (*raw, *weighted)


def executions(runs):
    values = {}
    for task, lang in itertools.product(["cs", "cmg"], ["java", "python"]):
        domain = {r["sample_id"] for r in read(DATA / task / (lang + ".csv"))}
        require(len(domain) == 400, "Benchmark ID count changed")
        with gzip.open(OBS / f"{task}_{lang}.csv.gz", "rt", encoding="utf8", newline="") as f:
            for rid, group in itertools.groupby(csv.DictReader(f), key=lambda r: r["run_id"]):
                require(rid not in values, "Repeated run block " + rid)
                run = runs[rid]
                require(run["task"].lower() == task and run["language"] == lang, "Wrong split")
                values[rid] = reduce_run(run, group, domain)
    require(set(values) == set(runs), "Missing score blocks")
    return values


def build(out):
    rows = read(DATA / "runs.csv")
    runs = {r["run_id"]: r for r in rows}
    require(len(rows) == len(runs), "Repeated run ID")
    scores = executions(runs)
    selection.build(out, runs, scores)
    catalog = {r["model"]: r["family"] for r in read(DATA / "models.csv")}
    selected, sweep, controls = defaultdict(list), defaultdict(list), defaultdict(list)
    for rid, r in runs.items():
        key = (r["task"], r["language"], r["model"])
        if r["table4"] == "1":
            selected[key].append(rid)
        if r["sweep"] == "1":
            sweep[key + (r["setting"],) + tuple(r[k] for k in CONFIG)].append(rid)
        if r["table6"] == "1":
            controls[key + (r["remasking"],)].append(rid)

    def summary(ids):
        return [x for j in (0, 1) for x in stats(scores[i][j] for i in ids)]

    def total(ids, column):
        return sum(int(runs[i][column]) for i in ids)

    require((len(selected), len(controls), len(sweep)) == (64, 56, 733), "Study design changed")
    write(out, "run_metrics.csv", "run_id bleu rouge_l id_weighted_bleu id_weighted_rouge_l",
          [[i, *scores[i]] for i in sorted(scores, key=int)])
    write(out, "rq1/table04_quality.csv",
          TRIAL + " family executions " + SCORES + " rows empty timeouts id_weighted_bleu id_weighted_rouge_l run_ids",
          [[*key, catalog[key[2]], len(ids), *summary(ids), total(ids, "rows"), total(ids, "empty"),
            total(ids, "timeouts"), *[mean(scores[i][j] for i in ids) for j in (2, 3)], " ".join(ids)]
           for key, ids in sorted(selected.items())])
    write(out, "rq1/table05_settings.csv", TRIAL + " execution " + " ".join(CONFIG) + " run_id",
          [[*key, runs[rid]["execution"], *[runs[rid][k] for k in CONFIG], rid]
           for key, ids in sorted(selected.items()) for rid in ids])
    averages = []
    for task, lang in itertools.product(("CS", "CMG"), ("java", "python", "both")):
        for fam in ("dLLM", "AR"):
            cells = [summary(ids) for (t, l, m), ids in selected.items()
                     if task == t and lang in ("both", l) and catalog[m] == fam]
            averages.append([task, lang, fam, mean(c[0] for c in cells), mean(c[2] for c in cells)])
    write(out, "rq1/family_means.csv", "task language family bleu rouge_l", averages)
    # Retain the old mixed-environment diagnostic for archival comparisons only.
    ids = ["2328", "2329", "2330"]
    write(out, "rq1/dream_coder_sensitivity.csv", "scope executions " + SCORES + " run_ids",
          [[label, len(g), *summary(g), " ".join(g)] for label, g in [
              ("all", ids), ("same_environment", [i for i in ids if runs[i]["execution"] != "server_run_1"])]])
    write(out, "rq2/sweeps.csv",
          TRIAL + " setting " + " ".join(CONFIG) + " executions " + SCORES +
          " missing duplicates empty failures timeouts run_ids",
          [[*key, len(ids), *summary(ids),
            *[total(ids, c) for c in ("missing", "duplicates", "empty", "failures", "timeouts")],
            " ".join(ids)] for key, ids in sorted(sweep.items())])
    table6 = []
    for key in sorted(set(k[:3] for k in controls)):
        entropy, random = [controls[key + (strategy,)] for strategy in ("entropy", "random")]
        common = {tuple(runs[i][f] for f in CONFIG if f != "remasking") for i in entropy + random}
        require(len(common) == 1 and entropy and random, f"Unmatched controls {key}")
        left, right = summary(entropy), summary(random)
        table6.append([*key, *next(iter(common)), len(entropy), *left, len(random), *right,
                       right[0]-left[0], right[2]-left[2], " ".join(entropy), " ".join(random)])
    write(out, "rq2/table06_remasking.csv", TRIAL + " max_new_tokens steps temperature block_length "
          "entropy_n entropy_bleu entropy_bleu_sd entropy_rouge_l entropy_rouge_l_sd "
          "random_n random_bleu random_bleu_sd random_rouge_l random_rouge_l_sd "
          "delta_bleu delta_rouge_l entropy_ids random_ids", table6)
