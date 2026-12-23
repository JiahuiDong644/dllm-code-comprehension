# Beyond Left-to-Right: An Empirical Study of Diffusion Large Language Models for Code Comprehension

[Quick start](#quick-start) · [Datasets](datasets/README.md) · [Model runners](models/README.md) · [Results](results/README.md) · [中文说明](docs/README.zh-CN.md)

This repository accompanies an empirical comparison of **nine diffusion language models and seven autoregressive models**. It covers code summarization (CS), commit message generation (CMG), decoding parameters, inference efficiency, long-context tasks, and repository question answering.

The main tables can be rebuilt **offline with Python 3.10+** from sample-level scores. You can also inspect the evaluated inputs, reference answers, predictions and individual scores without running any model or contacting an API.

## Browse individual results

[JSON field guide](results/records.md) · [All 2,398 result paths](results/json_index.csv) · [Input and reference texts](datasets/README.md)

| Study | Open sample files |
|---|---|
| RQ1 | [124 executions by model and language](results/rq1/json/README.md) · [Example with individual BLEU and ROUGE-L scores](results/rq1/json/cmg/java/codellama_7b_instruct_hf/quality__2327.json) |
| RQ2 | [Decoding sweeps and matched remasking runs](results/rq2/json/README.md) |
| RQ3 | [Function-level timing and cost](results/rq3/json/README.md) |
| RQ4 | [CUSA responses and README generation](results/rq4/json/README.md) |
| RQ5 | [Direct and Agent answers with final scores](results/rq5/json/README.md) |

To display one sample with its input, reference, answer and scores, run `python tools/records.py --run 2327 --sample cmg-java-0001`.

## Quick start

From the repository root, run the following commands.

```bash
python tools/reproduce.py --check
python -m unittest discover -s tests -v
```

The first command recomputes 20 CSV tables in a temporary directory and compares them with the committed results. To save a separate set of tables, choose a new output directory.

```bash
python tools/reproduce.py --out build/tables
python tools/reproduce.py --scope qa --out build/qa
```

Use `--scope short` for RQ1–2, `--scope long` for RQ3–4, and `--scope qa` for RQ5. Omitting the scope runs all five questions. See [reproduction levels](docs/reproduction.md) for text scoring, generation, and plotting.

## Research questions

| Question | Scope | Key outputs |
|---|---|---|
| RQ1 · How do the model families compare? | CS and CMG in Java and Python, 64 model–task–language combinations | [Table 4](results/rq1/table04_quality.csv) · [Actual settings](results/rq1/table05_settings.csv) · [Family means](results/rq1/family_means.csv) |
| RQ2 · How sensitive are scores to decoding choices? | Length, diffusion steps, remasking, temperature, and block size | [Selected values](results/rq2/selection.csv) · [Candidate scores](results/rq2/candidate_scores.csv) · [733 parameter groups](results/rq2/sweeps.csv) · [Table 6](results/rq2/table06_remasking.csv) |
| RQ3 · What does inference cost? | 30 Python functions, three diffusion models, and two AR models with KV cache on and off | [Table 7](results/rq3/table07_efficiency.csv) · [Figure data](results/rq3/figure07_points.csv) |
| RQ4 · What changes with long inputs and outputs? | CUSA retrieval and README generation | [Table 8](results/rq4/table08_cusa.csv) · [Table 9](results/rq4/table09_readme_lexical.csv) · [Table 10](results/rq4/table10_readme_quality.csv) · [Table 11](results/rq4/table11_readme_format.csv) |
| RQ5 · How do repository tools affect answers? | SWE-QA-Pro, 259 matched questions across 26 repositories | [Table 12](results/rq5/table12_scores.csv) · [Table 13](results/rq5/table13_question_types.csv) · [Pairing decisions](results/rq5/pairs.csv) |

### Reading the results

![Mean CS and CMG scores for autoregressive and diffusion models](docs/figures/rq1.png)

Each model contributes equally to its family mean. Java and Python have equal weight. On CS, diffusion models average 21.71 and 21.29 for BLEU and ROUGE-L. AR models average 18.13 and 16.30. On CMG, the corresponding averages are 25.09 and 15.17 for diffusion models and 17.81 and 10.34 for AR models. The [analysis notes](docs/analysis.md) describe coverage, repeated observations and protocol limitations.

**RQ1 update.** [26 new executions](datasets/rq1_replacements.csv) replace earlier results for LLaDA-1.5, Dream-Coder, Stable-DiffCoder and Mercury Edit 2. Table 4 uses 124 active executions. The [selection audit](docs/configuration-selection.md) links 65 standard parameter choices and two separate mixed-step DreamOn checks to their bilingual evidence. The 26 superseded executions remain available for audit only.

![Mercury 2 direct and agent scores on matched repository questions](docs/figures/rq5.png)

For Mercury 2, the mean paired score increased from 29.98 to 39.22 out of 50. Scores improved on 227 questions, tied on eight, and declined on 24. One Direct record has no matching Agent score. The [external Claude baseline](results/observations/external_baseline.csv) is a published comparison, excluded from the matching procedure.

## Datasets and code

| Directory | Contents |
|---|---|
| [datasets](datasets/README.md) | Benchmark identifiers, exact input and reference hashes, [model names](datasets/models.csv), and [run assignments](datasets/runs.csv) |
| [models](models/README.md) | Generation programs grouped by RQ, task, and model family. [Entry-point index](models/index.csv) |
| [metrics](metrics/README.md) | Text scoring, aggregation, efficiency estimates, and question pairing |
| [results](results/README.md) | Sample-level observations, run-level metrics, and tables for each RQ |
| [tools](tools) | Offline replay, optional text verification, model planning, and plots |
| [tests](tests) | Regression tests for coverage, score rules, parameters, and seed reuse |

The Git tree contains **918,713 short-task score records from 2,296 distinct run files**. Some runs support multiple comparisons. The JSON files preserve per-sample predictions and reference texts. Shared input files include the actual perturbed CS and CMG samples. The [data guide](datasets/README.md) lists the upstream sources and 18 long-input redactions. Private run logs, API request IDs, credentials used for inference and model weights stay outside the release. [Third-party notices](THIRD_PARTY_NOTICES.md) identify external components and published results.
