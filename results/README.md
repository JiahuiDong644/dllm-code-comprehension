# Results and units

**[Individual predictions, references and scores](records.md)** · [RQ1](rq1/json/README.md) · [RQ2](rq2/json/README.md) · [RQ3](rq3/json/README.md) · [RQ4](rq4/json/README.md) · [RQ5](rq5/json/README.md)

Use [json_index.csv](json_index.csv) for programmatic access or `python tools/records.py --check` to compare every JSON record with its observation CSV. For very small README BLEU values use the sample records or their unrounded aggregates. The nine-decimal table CSV can round a small nonzero number to zero.

Run `python tools/reproduce.py --check` from the root to rebuild the following tables in a temporary directory. The study snapshot in this repository incorporates the audited replacement runs. It supersedes earlier draft values.

| Input observations | Aggregation | Outputs |
|---|---|---|
| [CS Java](observations/cs_java.csv.gz), [CS Python](observations/cs_python.csv.gz), [CMG Java](observations/cmg_java.csv.gz), [CMG Python](observations/cmg_python.csv.gz) | Per execution, then equal weight across executions | [Run metrics](run_metrics.csv), [RQ1](rq1), [RQ2](rq2) |
| [Efficiency measurements](observations/efficiency.csv) | Average within each function and then across functions | [RQ3](rq3) |
| [CUSA sample accounting](observations/cusa.csv) | Weighted by the number of included benchmark IDs | [CUSA](rq4/table08_cusa.csv) and [buckets](rq4/cusa_buckets.csv) |
| [README sample scores](observations/readme.csv) | Bucket and model means, with separate format statistics per run | [RQ4](rq4) |
| [Question scores](observations/swe_qa_pro.csv), [external baseline](observations/external_baseline.csv) | Matched questions only for Mercury 2. External rows carried separately | [RQ5](rq5) |

The compressed CSVs are standard gzip files. Each contains `run_id, sample_id, occurrence, status, bleu, rouge_l`. An occurrence number distinguishes more than one stored row for the same sample. Blank standard deviations mean a single execution. A numeric zero is an observed or policy-assigned value.

CS and CMG scores use 0–100. Deltas in Table 6 are random minus entropy in points. CUSA and README lexical scores are on 0–1. README format adoption uses percent. RQ5 dimensions are scored from 1 to 10, with a maximum total of 50. The external total is preserved as reported even if rounded dimension means sum to a different value.

## Selection and run versions

Use the [per-axis choices](rq2/selection.csv) and [ranked scores](rq2/candidate_scores.csv) to audit [Table 5](rq1/table05_settings.csv). The [replacement ledger](../datasets/rq1_replacements.csv) connects earlier IDs to the 26 new executions. The [Dream-Coder sensitivity table](rq1/dream_coder_sensitivity.csv) is a diagnostic for the superseded 2328–2330 group. It has no role in the current family averages.

## Figures

The following are regenerated diagnostic views. The underlying CSVs support alternative layouts.

[Short-task comparison](../docs/figures/rq1.png) · [Remasking deltas](../docs/figures/rq2.png) · [Efficiency](../docs/figures/rq3.png) · [CUSA by length](../docs/figures/rq4.png) · [Paired QA](../docs/figures/rq5.png)

The [dataset profile](table02_datasets.csv) is a source snapshot. Table 3 describes transformations in the manuscript. Tables 4 through 13 and the associated run, sensitivity, and chart summaries are the outputs of the offline replay.
