# Scoring and aggregation

The default workflow uses the Python standard library. [short.py](short.py), [long.py](long.py), and [qa.py](qa.py) are the offline aggregation paths. They validate observations before computing summaries. [Study decisions](../docs/analysis.md) records the exceptional denominators.

## Scoring from text

[Text scoring](text.py) reproduces the historical camel-case preprocessing and character-based sentence BLEU-4. Character n-grams include spaces. For summaries, the reference is the space-joined docstring token sequence and ROUGE-L uses `rouge==1.0.1`. Commit messages use the complete whitespace-token sequence and the LCS F1 score. These conventions differ across tasks. A higher recursion limit prevents the ROUGE implementation from silently losing credit on long outputs.

[rescore_text.py](../tools/rescore_text.py) checks input hashes before running the scorer. It uses the repository JSON by default. `--data` selects a separately held source bundle. The [record guide](../results/records.md) documents row-level validation and score units.

## Efficiency

[The estimator](efficiency/recalculate_efficiency.py) and [model profiles](efficiency/model_profiles.json) document the compute assumptions. FLOPs are modeled estimates, not hardware counters. A recorded forward trace takes precedence. LLaDA estimates use full-sequence passes. For Stable-DiffCoder, the table uses the output-aware commit scenario because actual forward traces were unavailable. AR costs distinguish KV-on and KV-off decoding. Throughput is the arithmetic mean of per-function output tokens divided by decoding time.

With local raw efficiency measurements, use a new output directory.

```bash
python metrics/efficiency/recalculate_efficiency.py \
  --input-root /path/to/local_data/long/RQ3/rq3_efficiency/metrics_efficiency \
  --raw-root /path/to/local_data/long/RQ3/rq3_efficiency/result \
  --output-dir build/efficiency
python -m unittest discover -s metrics/efficiency
```

## Long tasks

[long.py](long.py) aggregates CUSA scores and README dimensions. For optional README rescoring use an isolated environment matching [the pinned versions](readme/requirements-lock.txt). Set `README_SOURCE` to the directory with the four run folders, `README_RESULTS` to a new working directory, and `README_EVALUATOR` to a locally reviewed copy of the scoring script at [the recorded upstream revision](readme/official_source.json). Run `python metrics/readme/recompute.py`. It validates the evaluator digest. Missing NLTK resources may require a download. The [format analyzer](readme_format.py) writes beside its inputs, so use a disposable copy of the input run folders for that command.
