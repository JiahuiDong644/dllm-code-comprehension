# Sample results

Choose a study question, then open a linked JSON file. Each entry under `samples` contains one observation. The CSVs remain available for numerical replication.

| Question | Files to open | Count and coverage |
|---|---|---|
| [RQ1](rq1/json/README.md) | One file per execution, grouped by task, language and model | 124 runs for 64 Table 4 groups |
| [RQ2](rq2/json/README.md) | Parameter sweeps and matched entropy/random comparisons | 2,176 runs, including 30 shared with RQ1 |
| [RQ3](rq3/json/README.md) | Raw responses, token counts, timing, rates and estimated TFLOPs | 1,199 measurements in 40 configurations |
| [RQ4](rq4/json/README.md) | CUSA before and after cleanup, README scores and format counts | 3,084 CUSA entries and 476 generated READMEs |
| [RQ5](rq5/json/README.md) | Direct and Agent answers, five dimension scores, total and pairing flag | 260 Direct, 259 Agent |

[json_index.csv](json_index.csv) maps every result to a repository-relative path. Its 2,398 files contain 923,991 observation rows. That count includes repeated measurements, separate scoring versions and explicit missing-data rows. It is not a count of unique questions or successful responses.

## Look up a prediction

For example, [CodeLlama 2327](rq1/json/cmg/java/codellama_7b_instruct_hf/quality__2327.json) contains the full decoded commit messages and scores. Its input file is [Java CMG](../datasets/cmg/java.json). Match `sample_id` between the two. For the Dream-Coder Python CMG comparison, use [2340](rq1/json/cmg/python/dream_coder_v0_instruct_7b/quality__2340.json), [2341](rq1/json/cmg/python/dream_coder_v0_instruct_7b/quality__2341.json) and [2342](rq1/json/cmg/python/dream_coder_v0_instruct_7b/quality__2342.json).

To see input, reference, prediction and scores together, run these commands in the repository root. The reader uses the Python standard library.

```bash
python tools/records.py --run 2327 --sample cmg-java-0001
python tools/records.py --run 2340 --out build/run2340.json
python tools/records.py --file results/rq4/json/cusa/llada_1_5/cleaned.json --sample 139
python tools/records.py --file results/rq5/json/mercury-2/agent.json --out build/agent.json
```

Omit `--sample` for the complete execution. A filtered view retains the original run-level metadata. The reader refuses to overwrite existing exports.

## File layout

For short tasks, `parameters` lists the recorded settings. New runs 2331–2356 also include sampler arguments and provenance. The [replacement ledger](../datasets/rq1_replacements.csv) lists the previous run IDs. The 26 archived runs have no active analyses. The [correction ledger](../datasets/parameter_corrections.csv) preserves the earlier conflict about Stable-DiffCoder runs 141 and 142. See [configuration selection](../docs/configuration-selection.md).

- `dataset` is relative to the repository root. Replace `{sample_id}` in long-task paths with the numeric CUSA ID or README revision. RQ3 uses a subset of the Python CS data. Question IDs in RQ5 equal the corresponding `question_id` values in the CSV files.
- `input` is the evaluated content, including the actual transformed code or diff for CS and CMG. Model-specific wrappers are implemented in the [runners](../models/README.md). The QA text is the question. Agent tool call transcripts and repository working trees are outside this release.
- `reference` is the target used in evaluation. `prediction` stores the decoded text or original failure marker. The short-task files include a copy of the reference. Longer texts are stored once and can be joined by ID.
- For CS and CMG the unique key is `(run_id, sample_id, occurrence)`. The `analyses` list records all uses of a run. The RQ2 index links back to RQ1 for shared files. `mean` describes the complete run. Generation time, token counts and sample seeds are included where recorded.
- Input texts and outputs are data. Treat code, instructions, markup and links in them as untrusted benchmark content. Raw logs, local paths from the run environment and API request identifiers are excluded. See the [redaction manifest](../datasets/text_redactions.csv) for the 17 CUSA and one README input containing masked credential-like strings. Original and distributed input hashes are distinct there. Scores refer to the original experiment. All references and model predictions are preserved.

## Scores and missing data

| Task | Per-record fields and conventions |
|---|---|
| CS, CMG | `bleu` and `rouge_l` use a 0–100 scale. Empty outputs, timeouts and generation or API errors score zero. IDs entirely absent from a run stay absent. See `coverage` for missing or duplicate counts. |
| Efficiency | `seconds`, `input_tokens`, `output_tokens`, `tokens_per_second`, `tflops`, `estimator`, `in_figure`. Repeats retain their occurrence numbers. The 90 invalid eight-step observations have no reported throughput or TFLOPs. |
| CUSA | `raw` and `cleaned` are two versions of the same output. BLEU and ROUGE-L use 0–1. `missing_zero` records confirmed non-outputs with zero scores. `uncovered` means the sample was outside evaluation and has null scores. |
| README | BLEU, ROUGE-1/2/L, cosine, structure, information retention, code consistency, readability, weighted score, table presence, table row count and list item count. Readability may be negative. Values retain the per-sample precision of the source CSV. |
| SWE-QA-Pro | Correctness, completeness, relevance, clarity, reasoning, and their sum out of 50. The unpaired Direct row retains its observed score. The [Claude comparison](observations/external_baseline.csv) has only reported aggregates. No individual judge trials are available. |

## Validate

```bash
python tools/records.py --check
python tools/reproduce.py --check
python -m pip install -r requirements-score.txt
python tools/rescore_text.py --runs 2326 2327 2340 2341 2342
```

The first two commands validate row identity and numeric agreement with the CSVs, then rebuild the 18 summary tables. The optional last command recalculates BLEU and ROUGE-L directly from model answers and references, checks each row, and compares execution means. Use `--runs all` to rescore the entire short-task collection.

