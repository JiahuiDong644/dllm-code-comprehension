# Analysis decisions

## RQ1 · Quality

The unit of aggregation is a stored execution. Average sample scores within each execution, then take the arithmetic mean across executions. Report sample standard deviation only when there is more than one execution. A family average gives equal weight to each model and language.

- **Dream-Coder, both tasks.** The 12 current runs use distinct seed bases. All 4,800 positions are included. Empty predictions contribute zero in CMG (10 Java, 5 Python) and CS (7 Java, 0 Python). Java CS input 224 was truncated from 4,141 to 4,096 tokens in each run. The [mixed-environment sensitivity analysis](../results/rq1/dream_coder_sensitivity.csv) describes archived Python CMG runs 2328–2330 only.
- **CodeLlama, Java CMG.** The actual one-shot plain-text prompt was retained. All 400 generations reached the 256-token limit. Of these, 398 contained line breaks and 249 began with the complete demonstration answer. Full decoded responses were scored without first-line extraction. The result is specific to this prompting and stopping setup.
- **LLaDA-8B, Java CS.** The source has 411 rows for 400 IDs. The main mean preserves every stored row. The ID-weighted sensitivity values first average repeats within an ID.
- **Mercury 2, Python CS.** The same filtered sample is absent in each execution. The denominator is 399 per run. Missing rows were not imputed.
- **DreamOn, Java CMG.** The three Table 4 executions use 256, 128 and 256 steps. The spread also reflects this configuration difference. Table 6 uses its own matched settings.
- **Stable-DiffCoder, CMG.** Runs 2355 and 2356 used entropy remasking with 64 output tokens, 128 steps, temperature 0 and block length 2. Both store the sampling arguments and transfer-call counts. The [correction ledger](../datasets/parameter_corrections.csv) concerns archived runs 141 and 142 only.

The [selection procedure](configuration-selection.md) describes the bilingual composite, controls and audit scope. The [replacement ledger](../datasets/rq1_replacements.csv) links historical IDs to current runs. For each model, the combined settings were evaluated in their own executions.

## RQ2 · Parameter sensitivity

Table 6 compares matched settings. Deltas are random minus entropy before rounding. DreamOn Java CMG uses three executions of each strategy at 128 steps, 128 output tokens, temperature 0.1 and block length 1. Two entropy timeouts in one execution count as zero. The original three all-failure random runs at 256/256 were superseded. Dream-Coder Java CS uses two entropy runs because another source file identified a different model. All other cells use three executions.

The length-1024 CS audit found 114 recursion failures in the historical ROUGE scorer. Re-evaluating those examples recovered nonzero scores in 77 cases and changed the means of 20 files. The checked-in scores include these corrections. The sweep summary separates actual configurations. The dedicated 128/128 entropy reruns remain distinguishable from the earlier length sweep.

## RQ3 · Efficiency

The measurements contain 1,199 rows in 40 settings. Three step-8 settings with no usable outputs are retained with `in_figure=0`. Figure data use 37 distinct source settings. The three diffusion baselines appear on both axes, resulting in 40 plotted rows. LLaDA-1.5 has 29 functions at length 2,048. No missing function is interpolated.

## RQ4 · Long inputs and outputs

Each CUSA version is a separate evaluation. For Llama-2, 26 observations and 231 confirmed non-returns produce a denominator of 257. Mercury Edit 2 covers 194 inputs, with 63 marked uncovered. Its uncovered buckets are left blank. For README, the three Mercury 2 executions and one Claude execution each cover the same 119 revisions. Format adoption is computed per execution before taking the Mercury mean and sample standard deviation.

## RQ5 · Repository questions

[Pair membership](../results/rq5/pairs.csv) preserves the unmatched question. The comparison uses the intersection of question IDs in the two modes. Scores are final observations. The repository cannot establish how individual underlying judge trials were combined. The Claude scores are external published values. The paired analysis uses only Mercury 2.
