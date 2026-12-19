# Data guide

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

The study describes assignment rewrites, comparisons with reversed operands, arithmetic rewrites, added comments, declaration movement and loop conversion. These descriptions do not determine the exact edits or their order. The original transformation pipeline and its full random state were unavailable for this release. Input hashes verify equality but cannot reconstruct source code. Unmodified upstream files alone are insufficient for exact inference replay.

To check a separately obtained set of transformed inputs, prepare four UTF-8 files named `cs_java.jsonl`, `cs_python.jsonl`, `cmg_java.jsonl` and `cmg_python.jsonl`. Each line needs `sample_id` and `perturbed_code` in manifest order. A ZIP with those four files at its root is also supported.

```bash
python tools/verify_perturbations.py /path/to/inputs
```

For repository QA, `question_id` is the SHA-256 digest of a compact UTF-8 JSON array of the repository slug, full commit ID and exact question, with `ensure_ascii=False` and separators `(",", ":")`. See [question_id](../metrics/qa.py). For README, the revision is the common key for quality and format scores. CUSA uses the original numeric ID and input-length bucket.

## Run assignments

[Runs](runs.csv) records the source hash, execution label, actual configuration, and coverage statistics. The `table4`, `sweep` and `table6` columns are independent membership flags. Selecting a run more than once across analyses does not create additional independent evidence. Run numbers are stable keys and may have gaps. Unsupported candidates, known model mislabels and superseded complete failures are excluded. Rows with recoverable coverage issues remain identified.

[Replications](replications.csv) describes the eight replacement or supplementary executions, including seed bases, device types and software versions. The local and remote copies of the same DiffuCoder execution are counted once. Two Dream-Coder executions share a seed sequence. See the [selection notes](../docs/analysis.md).
