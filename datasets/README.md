# Data guide

## Experimental inputs and reference answers

[CS Java](cs/java.json) · [CS Python](cs/python.json) · [CMG Java](cmg/java.json) · [CMG Python](cmg/python.json) · [CUSA](cusa/text) · [README](readme/text) · [SWE-QA-Pro](swe_qa_pro/questions.json)

The JSON field `input` holds the experimental text. For CS and CMG this is the exact `perturbed_code` string. `reference` is the scoring target. RQ3 reuses the 30 [indexed](efficiency/functions.csv) Python CS functions. [Sample results](../results/records.md) use the same IDs.

For 17 CUSA inputs and one README input, credential-like strings in benchmark code were replaced by `[REDACTED]`. Each affected record includes both original and released SHA-256 values. See [text_redactions.csv](text_redactions.csv) for the complete list. The original manifest hashes still identify the study inputs. All 1,600 CS and CMG inputs are unchanged.

All tables are UTF-8 CSV files. Stable sample IDs connect observations to the inputs used in the study. The manifests contain source identifiers and SHA-256 digests. The original source and the exact experimental input can differ.

| Task | Source | Included manifests | Evaluation set |
|---|---|---|---:|
| CS | [CodeXGLUE code-to-text](https://github.com/microsoft/CodeXGLUE/tree/main/Code-Text/code-to-text) | [Java](cs/java.csv) · [Python](cs/python.csv) | 400 + 400 |
| CMG | [MCMDEval+ study](https://github.com/Pengyu03/LLM-Commit-Message-Generation) | [Java](cmg/java.csv) · [Python](cmg/python.csv) | 400 + 400 |
| Efficiency | Subset of the Python CS inputs | [Functions](efficiency/functions.csv) | 30 |
| CUSA | [LongCodeU](https://arxiv.org/abs/2503.04359) | [Instances](cusa/instances.csv) | 257 |
| README | [generate-readme-eval](https://huggingface.co/datasets/patched-codes/generate-readme-eval) | [Repository revisions](readme/repositories.csv) | 119 |
| Repository QA | [SWE-QA-Pro Bench](https://huggingface.co/datasets/TIGER-Lab/SWE-QA-Pro-Bench) | [Questions](swe_qa_pro/questions.csv) | 260 Direct, 259 Agent |

The CMG label follows the manuscript. The reference project also uses the name MCMD+. Project, revision, diff ID, and byte-level text hashes identify the actual subset more precisely than the collection name alone. Dataset counts and descriptive statistics are provided in [Table 2](../results/table02_datasets.csv). The original Java CMG mean length is 554.04 tokens and the transformed mean is 681.45. These describe different inputs.

## Exact input identity

For CS and CMG, `source_id` is the original URL or diff ID. `position` starts at 1 within a task and language. `sample_id` encodes that position, for example `cmg-java-0001`. Hash the UTF-8 bytes of the decoded input string with no stripping or newline normalization. For CS the reference is `" ".join(docstring_tokens)`. For CMG it is the original `msg` string. Input hashes refer to the actual `perturbed_code` string.

The study describes assignment rewrites, comparisons with reversed operands, arithmetic rewrites, added comments, declaration movement and loop conversion. These descriptions do not determine the exact edits or their order. The original transformation pipeline and its full random state were unavailable. The resulting input strings are provided directly in the JSON files. Use `python tools/records.py --check` to verify their hashes.

To check a separately obtained set of transformed inputs, prepare four UTF-8 files named `cs_java.jsonl`, `cs_python.jsonl`, `cmg_java.jsonl` and `cmg_python.jsonl`. Each line needs `sample_id` and `perturbed_code` in manifest order. A ZIP with those four files at its root is also supported.

```bash
python tools/verify_perturbations.py /path/to/inputs
```

For repository QA, `question_id` is the SHA-256 digest of a compact UTF-8 JSON array of the repository slug, full commit ID and exact question, with `ensure_ascii=False` and separators `(",", ":")`. See [question_id](../metrics/qa.py). For README, the revision is the common key for quality and format scores. CUSA uses the original numeric ID and input-length bucket.

## Run assignments

[Runs](runs.csv) records the source hash, execution label, curated reported configuration, and coverage statistics. The `table4`, `sweep` and `table6` columns are independent membership flags. Selecting a run more than once across analyses does not create additional independent evidence. Run numbers are stable keys and may have gaps. Unsupported candidates, known model mislabels and superseded complete failures are excluded. Rows with recoverable coverage issues remain identified.

[Replacements](rq1_replacements.csv) records the 26 active reruns (2331–2356) and their previous IDs. The superseded rows retain their original paths and raw hashes. They have no current analysis flags. Use the [selection audit](../docs/configuration-selection.md) to trace parameters, scope and sampling arguments.

[Parameter corrections](parameter_corrections.csv) covers archived Stable-DiffCoder CMG runs 141 and 142 only. Their source headers recorded random and the author reported entropy. Both records retain the original parameters, raw hashes and sample checksums. New entropy executions supply the current Table 4 scores.

[Earlier replications](replications.csv) lists eight historical replacement or supplementary executions. The local and remote copies of the same DiffuCoder execution are counted once. The three older Dream-Coder runs 2328–2330 are archived.
