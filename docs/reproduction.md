# Reproduction guide

The following commands assume the repository root is the current directory. Use a new output directory for every export.

## 1. Verify the tables

Python 3.10 or later is sufficient for the default path. It was tested with Python 3.12. No model, external service or data download is involved.

```bash
python tools/verify.py
python tools/reproduce.py --check
python -m unittest discover -s tests -v
python -m unittest discover -s metrics/efficiency
```

The integrity check uses SHA-256. Reproduction loads the stored numeric observations, validates coverage, computes the tables, and checks them against the stored values. `--out build/replay` writes fresh CSVs. Nine decimal places are stored for computed values. Rounding happens after each table calculation.

## 2. Trace one number

For the Python Dream-Coder CMG result, locate the row in [Table 4](../results/rq1/table04_quality.csv). The run IDs are 2328, 2329 and 2330. Join these IDs to [run metrics](../results/run_metrics.csv), the [run manifest](../datasets/runs.csv), and the [replication environments](../datasets/replications.csv). The three 400-row executions contribute equal weight. The combined result is 15.38 BLEU and 9.17 ROUGE-L.

For RQ5, open [pair membership](../results/rq5/pairs.csv). Exclude `direct_only` before averaging. The sum of the five dimensions is validated against each stored total. [Table 13](../results/rq5/table13_question_types.csv) reports results by question type. Only final scores are required for this step.

## 3. Recompute scores from text when available

Input texts, code diffs, README contents, model answers and raw logs are not distributed in this Git tree. The optional text workflow expects a separately held copy. The offline score workflow above is complete without those files.

```bash
python tools/verify_perturbations.py /path/to/input-folder
python tools/rescore_text.py --data /path/to/local_data
python -m pip install -r requirements-score.txt
python tools/rescore_text.py --data /path/to/local_data --runs 2328 2329 2330
```

`--runs all` recomputes the 2,270 short-task execution means from decoded text. The optional text source can also be a ZIP containing `local_data/` at its root.

| Path relative to local_data | Expected contents |
|---|---|
| `inputs/codesum_{java,python}_sample.jsonl` | URL, perturbed_code, docstring_tokens |
| `inputs/commitmsg_{java,python}_sample.jsonl` | diff_id, perturbed_code, msg |
| `inputs/cusa/<bucket>.json` | ID, prompt and answer records |
| `inputs/readme/<bucket>.json` | Repository contents, revision and reference README |
| `predictions/<run_id>.jsonl` | Ordered sample_id and generated_msg records, retaining repetitions |
| `swe_qa_pro/mercury-2.{direct,agent.final}.scored.jsonl` | Scored questions with repo, commit_id, question, reference_answer, answer_source, dimension scores and total_score |

[Generation instructions](../models/README.md) and [additional scoring instructions](../metrics/README.md) describe the optional GPU, API and benchmark dependencies. Exact generated strings can vary across runtimes and model revisions.

## 4. Plot diagnostic views

```bash
python -m pip install -r requirements-plot.txt
python tools/plot.py --out build/figures
```

This writes five PNG summaries, one per research question. These views use the checked-in aggregate tables. See [results](../results/README.md) for the inputs of each analysis.
