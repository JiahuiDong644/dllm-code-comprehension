"""Reconstruct the per-axis RQ2 ranking without reading rounded result tables."""
from collections import defaultdict
from statistics import mean

from .common import require, write


AXES = {
    "max_new_tokens": "max_new_tokens_",
    "steps": "diffusion_steps_",
    "remasking": "remask_",
    "temperature": "temperature_",
    "block_length": "block_length_",
}
LANGUAGES = ("java", "python")


def parameter(run, field):
    value = run[field]
    if not value:
        return None
    if field == "remasking":
        return value
    return float(value) if field == "temperature" else int(value)


def build(out, runs, scores):
    sweeps = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    selected = defaultdict(list)
    for rid, row in runs.items():
        key = row["task"], row["model"]
        if row["sweep"] == "1":
            sweeps[key][row["setting"]][row["language"]].append(rid)
        if row["table4"] == "1":
            selected[key].append(rid)

    choices, details = [], []
    for key, groups in sorted(sweeps.items()):
        mixed = key == ("CMG", "dreamon_v0_7b")
        scope = "mixed_steps" if mixed else "standard"
        # A block length is logged for DiffuCoder but is unused by its sampler.
        paired = {name: group for name, group in groups.items()
                  if set(group) == set(LANGUAGES)
                  and not (key[1] == "diffucoder_7b_cpgrpo" and name.startswith("block_length_"))}
        require("baseline" in paired, f"No paired reference for {key}")

        def unique(ids, field):
            values = {parameter(runs[rid], field) for rid in ids}
            require(len(values) == 1, f"Mixed {field} for {key} in {ids}")
            return next(iter(values))

        def value(name, field):
            return unique([rid for lang in LANGUAGES for rid in paired[name][lang]], field)

        if not mixed:
            for name in paired:
                delta = [k for k in AXES if value(name, k) != value("baseline", k)]
                require((not delta and name == "baseline") or
                        (len(delta) == 1 and name.startswith(AXES[delta[0]])),
                        f"Unexpected intervention for {key}: {name}")
        # Each execution has equal weight within its language, then each language has 1/2.
        means = {
            name: tuple(mean(mean(scores[i][m] for i in group[lang]) for lang in LANGUAGES)
                        for m in (0, 1))
            for name, group in paired.items()
        }
        ranges = [(min(v), max(v)) for v in zip(*means.values())]
        scaled = {
            name: tuple((v - lo) / (hi - lo) if hi > lo else 0.0
                        for v, (lo, hi) in zip(pair, ranges))
            for name, pair in means.items()
        }
        composite = {name: mean(pair) for name, pair in scaled.items()}
        for field, prefix in AXES.items():
            options = ["baseline"] + sorted(n for n in paired if n.startswith(prefix))
            if len(options) == 1:
                continue
            ranked = sorted(options, key=composite.get, reverse=True)
            best = ranked[0]
            require(composite[best] - composite[ranked[1]] > 1e-12,
                    f"Ambiguous maximum for {key} {field}")
            actual = unique(selected[key], field)
            require(actual in {value(n, field) for n in options}, f"Unobserved {key} {field}")
            choices.append([*key, scope, field, value("baseline", field), value(best, field),
                            actual, int(value(best, field) == actual), composite["baseline"],
                            composite[best], len(paired), len(ranked), " ".join(selected[key])])
            for rank, name in enumerate(ranked, 1):
                details.append([*key, scope, field, rank, name, value(name, field),
                                *means[name], *scaled[name], composite[name],
                                *[" ".join(paired[name][lang]) for lang in LANGUAGES]])

    write(out, "rq2/selection.csv",
          "task model scope parameter reference winner rq1_value matches reference_score "
          "winning_score pool_size options rq1_run_ids", choices)
    write(out, "rq2/candidate_scores.csv",
          "task model scope parameter rank setting value bleu rouge_l normalized_bleu "
          "normalized_rouge_l composite java_run_ids python_run_ids", details)
