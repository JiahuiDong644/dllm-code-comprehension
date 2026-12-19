"""Compute per-function efficiency, retrieval and README results."""
from collections import Counter, defaultdict
from statistics import mean

from .common import DATA, OBS, bucket_order, read, require, stats, write


def efficiency(out):
    functions = {r["sample_id"] for r in read(DATA / "efficiency/functions.csv")}
    data = read(OBS / "efficiency.csv")
    require(len(functions) == 30 and len(data) == 1199, "Efficiency coverage")
    points = defaultdict(lambda: defaultdict(list))
    for r in data:
        require(r["sample_id"] in functions, "Unknown efficiency input")
        if r["in_figure"] == "0":
            require(r["setting"] == "diffusion_steps_8", "Unexpected exclusion")
            continue
        n, t = int(r["output_tokens"]), float(r["seconds"])
        require(t > 0, "Invalid decoding time")
        key = r["model"], r["setting"], r["cache"]
        points[key][r["sample_id"]].append((n, float(r["tflops"]), n/t, t))
    require(len(points) == 37, "Unexpected number of efficiency settings")
    rows, plot = [], []
    for (model, setting, cache), functions in sorted(points.items()):
        per_id = [[mean(col) for col in zip(*group)] for group in functions.values()]
        values = [len(functions), *[mean(col) for col in zip(*per_id)]]
        if setting in ("baseline", "ar"):
            rows.append([model, cache, *values])
        if setting == "ar":
            axes = [("ar", 256)]
        elif setting == "baseline":
            axes = [("steps", 256), ("length", 256)]
        else:
            axes = [("steps" if setting.startswith("diffusion") else "length",
                     int(setting.rsplit("_", 1)[-1]))]
        for axis, value in axes:
            plot.append([model, axis, value, cache, *values])
    cols = " n output_tokens tflops tokens_per_second seconds"
    write(out, "rq3/table07_efficiency.csv", "model cache" + cols, rows)
    write(out, "rq3/figure07_points.csv", "model axis value cache" + cols, sorted(plot))


def cusa(out):
    index = {r["sample_id"]: r["bucket"] for r in read(DATA / "cusa/instances.csv")}
    groups = defaultdict(dict)
    for r in read(OBS / "cusa.csv"):
        key = r["model"], r["version"]
        sample = r["sample_id"]
        require(sample not in groups[key] and index[sample] == r["bucket"], "CUSA ID mismatch")
        require(r["status"] in ("observed", "missing_zero", "uncovered"), "Unknown CUSA status")
        if r["status"] == "missing_zero":
            require(key[0] == "Llama-2-7b-chat-hf" and float(r["bleu"]) == float(r["rouge_l"]) == 0,
                    "Wrong zero policy")
        if r["status"] == "uncovered":
            require(key[0] == "mercury_edit_2" and not r["bleu"] and not r["rouge_l"],
                    "Coverage incorrectly treated as a score")
        groups[key][sample] = r

    def summarize(sample):
        counts = Counter(x["status"] for x in sample)
        valid = [x for x in sample if x["status"] != "uncovered"]
        return [len(valid), counts["observed"], counts["missing_zero"], counts["uncovered"],
                *[mean(float(x[m]) for x in valid) if valid else None for m in ("bleu", "rouge_l")]]

    require(len(index) == 257 and len(groups) == 12, "CUSA coverage")
    summary, buckets = [], []
    for key, results in sorted(groups.items()):
        require(results.keys() == index.keys(), "Incomplete CUSA accounting")
        agg = summarize(list(results.values()))
        require(agg[0] == (194 if key[0] == "mercury_edit_2" else 257), "Bad denominator")
        require(agg[2] == (231 if key[0] == "Llama-2-7b-chat-hf" else 0), "Bad zero count")
        summary.append([*key, *agg])
        for b in sorted(set(index.values()), key=bucket_order):
            buckets.append([*key, b, *summarize([x for x in results.values() if x["bucket"] == b])])
    cols = " n observed missing_zero uncovered bleu rouge_l"
    write(out, "rq4/table08_cusa.csv", "model version" + cols, summary)
    write(out, "rq4/cusa_buckets.csv", "model version bucket" + cols, buckets)


def readme(out):
    data = read(OBS / "readme.csv")
    index = {r["revision"]: r["bucket"] for r in read(DATA / "readme/repositories.csv")}
    runs, groups = defaultdict(dict), defaultdict(list)
    for r in data:
        run, revision = r["model_run"], r["revision"]
        require(revision not in runs[run] and index[revision] == r["bucket"], "README ID mismatch")
        runs[run][revision] = r
        groups["Mercury 2" if run.startswith("mercury2-") else "Claude Sonnet 4.5"].append(r)
    require(len(runs) == 4 and len(index) == 119 and all(g.keys() == index.keys() for g in runs.values()),
            "README coverage")
    lexical, dimensions, formatting, detail = [], [], [], []
    metrics = ["cosine", "structural", "info_ret", "code_cons", "readability"]

    def means(rows, columns):
        return [mean(float(x[k]) for x in rows) for k in columns]

    for model, rows in sorted(groups.items()):
        dimensions.append([model, len(rows), *means(rows, metrics)])
        for bucket in sorted(set(index.values()), key=bucket_order):
            matched = [r for r in rows if r["bucket"] == bucket]
            lexical.append([model, bucket, len(matched), *means(matched, ["bleu", "rouge_l"])])
            detail.append([model, bucket, len(matched), *means(matched, metrics)])
    for model, records in sorted(runs.items()):
        fraction, tables, bullets = means(list(records.values()), ["has_table", "table_rows", "bullet_items"])
        formatting.append([model, 100*fraction, tables, bullets])
    mercury = [x[1:] for x in formatting if x[0].startswith("mercury2-")]
    require(len(mercury) == 3, "Expected three Mercury README runs")
    for i, label in enumerate(("mercury2-mean", "mercury2-sample-sd")):
        formatting.append([label, *[stats(v)[i] for v in zip(*mercury)]])
    write(out, "rq4/table09_readme_lexical.csv", "model bucket observations bleu rouge_l", lexical)
    write(out, "rq4/table10_readme_quality.csv", "model observations " + " ".join(metrics), dimensions)
    write(out, "rq4/readme_buckets.csv", "model bucket observations " + " ".join(metrics), detail)
    write(out, "rq4/table11_readme_format.csv",
          "run table_share_percent mean_table_rows mean_bullet_items", formatting)


def build(out):
    efficiency(out)
    cusa(out)
    readme(out)
