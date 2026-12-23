# Model generation

[Runner index](index.csv) · [Model catalog](../datasets/models.csv) · [Run settings](../datasets/runs.csv) · [Eight supplementary executions](../datasets/replications.csv)

The tree keeps model-specific prompting and decoding behavior visible. GPU paths, API credentials and endpoint addresses are supplied at runtime. The main reproduction command does not import these programs.

| Study part | Programs |
|---|---|
| RQ1 · Quality | [Code summaries](rq1/cs) and [commit messages](rq1/cmg), each split into `diffusion`, `ar`, and `api` |
| RQ2 · Parameter experiments | [Summary sweep](rq2/cs) and [commit-message sweep](rq2/cmg) |
| RQ3 · Efficiency | [Model runners](rq3/cs) and [AR cache benchmark](rq3/kv_benchmark.py) |
| RQ4 · Long context | [CUSA](rq4/cusa) and [README generation](rq4/readme) |
| RQ5 · Repository QA | [Direct and Agent entry points](rq5/README.md) |
| Replacements | [Five generator modules](replications) called by [replicate.py](../tools/replicate.py) |

## Replaying the 26 RQ1 replacements

[Replacement ledger](../datasets/rq1_replacements.csv) · [Sampling and scope](../docs/configuration-selection.md)

Inspect any run from 2331 through 2356 with `python tools/replicate.py 2331` (substitute the run ID). This prints its parameters without loading weights or contacting a service. Each published JSON includes the wrapper configuration, sampler arguments, artifact digests and environment. The GPU generator classes come from the language-specific scripts in this tree. The replay uses the versioned perturbed inputs directly, checks their hashes and sets the seed for each position.

| Generator | Checkpoint | Revision | Transformers |
|---|---|---|---|
| LLaDA-1.5 | GSAI-ML/LLaDA-1.5 | 84346fd91ba60252d260022201ad6fc5a3468fb2 | 4.46.3 |
| Dream-Coder | Dream-org/Dream-Coder-v0-Instruct-7B | 5d9e88c723af9045f362748b5284bdf43d9c501e | 4.46.2 |
| Stable-DiffCoder | ByteDance-Seed/Stable-DiffCoder-8B-Instruct | 10cdaf9b486f1cf0273ad968459dbe2d21a1482a | 5.3.0 |

For example, after setting up the matching GPU environment and reviewing the local checkpoint code, run the following command.

```bash
python tools/replicate.py 2331 --model-dir /path/to/LLaDA-1.5 --output build/r2331.jsonl --limit 3 --execute
```

For Stable-DiffCoder, the evaluation used a local entropy branch in `_get_transfer_index`. Ensure the local model code supports this branch. The active branch computes the following confidence before the existing masked-token selection.

```python
p = F.softmax(logits.to(torch.float64), dim=-1)
x0_p = torch.sum(p * torch.log(p + 1e-10), dim=-1)
```

The evaluated model-code SHA-256 was `ee82e04b9951952fc8d3f4cc1d16de4505fc737af3e721a6cc3b8d38e560de52`. The source model and weights are external. Rerunning on another system may produce different predictions.

Mercury Edit 2 runs 2349–2354 support inspection only through the replay tool. For a **paid** FIM rerun, the [Java](rq1/cmg/api/mercury-edit-2_commit_msg_java_repeat3.py) and [Python](rq1/cmg/api/mercury-edit-2_commit_msg_python_repeat3.py) programs use the original prompt and suffix, temperature 0.3 and a 64-token cap for three rounds per language. Supply distinct output folders. The source-runner digest in provenance identifies the template before the experiment wrapper set the cap. The published programs default to the evaluated cap. Never commit API logs, responses with request IDs, or credentials.

## Earlier replications

Use a Linux environment with CUDA, a compatible PyTorch build and Transformers for the selected checkpoint. Historical runs used different environments. See [replications.csv](../datasets/replications.csv) before choosing a version. Some checkpoint loaders use `trust_remote_code=True`. Use a trusted local checkpoint and review its code first.

To inspect a replacement configuration without loading any model, run the following command from the repository root.

```bash
python tools/replicate.py 2327
```

Omit `--data` to use the bundled JSON. For a separate local source, place the original input JSONL under `local_data/inputs`. Start with three samples. Explicit execution writes a new file and refuses to overwrite prior outputs.

```bash
python tools/replicate.py 2327 --data /path/to/local_data \
  --model-dir /path/to/CodeLlama-7b-Instruct-hf \
  --output build/codellama-trial.jsonl --limit 3 --execute
```

Use a fresh output path and omit `--limit 3` for all 400 samples. The eight earlier IDs are 2323–2330. The generator class, input SHA-256 checks, configuration and per-example seeds are selected by ID. The replay program has a new output wrapper. GPU kernels, package versions and checkpoint revisions may affect decoded text.

Other model files are the curated research entry points. Set `MODEL_DIR` to a local checkpoint before using the script-specific `--help`. The usual short-task flags are `--input_path`, `--output_path`, `--gpu_id`, `--max_new_tokens` and `--temperature`, with additional diffusion arguments where supported. Select settings from the run manifest. Defaults in a model file may describe another experiment. Six Python CMG autoregressive files marked `ar-recovered` are historical source candidates, with no claim of byte-identical provenance for every reported run.

## API models and long tasks

The 26 request scripts require `API_KEY`, `API_ENDPOINT`, `INPUT_DIR` and `OUTPUT_DIR`. For the Claude short-task SDK runners, supply a compatible base URL. For scripts using HTTP requests, supply the full compatible endpoint. Confirm the expected model identifier, headers, request schema, costs and input-sharing permissions before running a script. Use a new output directory per job. The short-task input directory contains files such as `codesum_java_sample.jsonl`. The CUSA and README scripts take the corresponding bucket directories. Review input selection and retry limits in each script.

The RQ3 cache benchmark supports a CPU-only configuration check.

```bash
python models/rq3/kv_benchmark.py run --model qwen --use-cache true \
  --input /path/to/local_data/inputs/codesum_python_sample_30.jsonl --dry-run
```

For actual benchmarking supply `--model-path` and an independent output location. The Llama-2 CUSA runner uses `MODEL_DIR`, `INPUT_DIR` and `OUTPUT_DIR`. Follow the individual diffusion runners for their file flags.
