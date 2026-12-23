# From RQ2 sweeps to RQ1 settings

[Ranked candidates](../results/rq2/candidate_scores.csv) · [RQ1 cross-check](../results/rq2/selection.csv) · [Actual settings](../results/rq1/table05_settings.csv) · [Run history](../datasets/rq1_replacements.csv)

## Selection procedure

The unit of selection is a task and a diffusion model. The [implementation](../metrics/selection.py) uses full-precision scores from the compressed observation files.

1. Within a setting, average the sample scores in each execution. Average executions within each language. Give Java and Python equal weight for each metric.
2. Build a common pool of settings with observations in both languages, including the reference. For each metric separately, subtract its minimum and divide by its range across the whole pool. A constant metric contributes zero. The scale is shared across parameter axes for that model and task.
3. The composite is the mean of normalized BLEU and normalized ROUGE-L. For each axis, rank its options together with the reference. The selected value maximizes this composite. All reported maxima are unique. A decrease in one raw metric is possible.
4. Check the actual joint settings in Table 5 against those values. Table 4 uses the recorded **joint executions**. A sweep score describes a single intervention and cannot supply the joint performance.

The candidate table repeats the reference for each parameter. The reference contributes once to the normalization pool. The table identifies both languages' run IDs. An option without observations in both languages has no bilingual rank. The matched remasking experiments in Table 6 have their own membership flag and comparisons.

## What is checked

All **65** standard fields agree with the selected values. Two further DreamOn CMG fields are descriptive checks. Its Java reference and RQ1 rows carry different step labels (256, 128, 256). The checks for output length and temperature agree, but the source rows do not establish a single controlled step setting. This distinction is recorded in the scope column.

The reference block length is 16 for LLaDA and Stable-DiffCoder. DiffuCoder accepts a block length with no effect on its sampler. Its block-length intervention labels are excluded before computing ranges, and the passed value remains available in Table 5. Dream-Coder records 1 in its wrapper. Its sampler receives no block size. Random remasking maps to the sampler's origin algorithm.

## Replacement executions

| Task | Model | Output limit | Steps | Remasking | Temperature | Active block length | Java IDs | Python IDs |
|---|---|---:|---:|---|---:|---:|---|---|
| CMG | LLaDA-1.5 | 256 | 256 | random | 0.8 | 128 | 2331–2333 | 2334–2336 |
| CMG | Dream-Coder | 1024 | 128 | random | 1.2 | — | 2337–2339 | 2340–2342 |
| CS | Dream-Coder | 64 | 64 | random | 0.8 | — | 2343–2345 | 2346–2348 |
| CMG | Mercury Edit 2 | 64 | — | — | 0.3 | — | 2349–2351 | 2352–2354 |
| CMG | Stable-DiffCoder | 64 | 128 | entropy | 0.0 | 2 | 2355 | 2356 |

These 26 executions replace the same number of earlier executions. The changes cover six parameter choices and a separate provenance issue for Stable-DiffCoder. RQ2 observations and the original Mercury 2 results remain unchanged. Every replacement has 400 source IDs. GPU sample seeds equal the recorded seed base plus the one-based position. The Mercury API supplied no controlled seed. API request identifiers and private logs are omitted.

Stable-DiffCoder originally had conflicting metadata. The [correction ledger](../datasets/parameter_corrections.csv) and the archived records 141 and 142 preserve the author correction and source headers. Current records 2355 and 2356 contain the observed entropy sampling arguments and transfer-call counts. These records provide the evidence for the current scores.

The [replacement ledger](../datasets/rq1_replacements.csv) pairs IDs by model, task, language and round. Each superseded file remains accessible with `rq = ["archive"]`, empty analyses and all three membership flags cleared. The original predictions and scores are retained. Select `table4=1` for RQ1. Use `python tools/reproduce.py --check` at the repository root to regenerate both the ranking and the published tables.
