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

## Local checkpoints

Use a Linux environment with CUDA, a compatible PyTorch build and Transformers for the selected checkpoint. Historical runs used different environments. See [replications.csv](../datasets/replications.csv) before choosing a version. Some checkpoint loaders use `trust_remote_code=True`. Use a trusted local checkpoint and review its code first.

To inspect a replacement configuration without loading any model, run the following command from the repository root.

```bash
python tools/replicate.py 2327
```

For a local test, `local_data/inputs` must contain the original input JSONL for that run. Start with three samples. Explicit execution writes a new file and refuses to overwrite prior outputs.

```bash
python tools/replicate.py 2327 --data /path/to/local_data \
  --model-dir /path/to/CodeLlama-7b-Instruct-hf \
  --output build/codellama-trial.jsonl --limit 3 --execute
```

Use a fresh output path and omit `--limit 3` for all 400 samples. The eight supported IDs are 2323–2330. The generator class, input SHA-256 checks, configuration and per-example seeds are selected by ID. The replay program has a new output wrapper. GPU kernels, package versions and checkpoint revisions may affect decoded text.

Other model files are the curated research entry points. Set `MODEL_DIR` to a local checkpoint before using the script-specific `--help`. The usual short-task flags are `--input_path`, `--output_path`, `--gpu_id`, `--max_new_tokens` and `--temperature`, with additional diffusion arguments where supported. Select settings from the run manifest. Defaults in a model file may describe another experiment. Six Python CMG autoregressive files marked `ar-recovered` are historical source candidates, with no claim of byte-identical provenance for every reported run.

## API models and long tasks

The 26 request scripts require `API_KEY`, `API_ENDPOINT`, `INPUT_DIR` and `OUTPUT_DIR`. For the Claude short-task SDK runners, supply a compatible base URL. For scripts using HTTP requests, supply the full compatible endpoint. Confirm the expected model identifier, headers, request schema, costs and input-sharing permissions before running a script. Use a new output directory per job. The short-task input directory contains files such as `codesum_java_sample.jsonl`. The CUSA and README scripts take the corresponding bucket directories. Review input selection and retry limits in each script.

The RQ3 cache benchmark supports a CPU-only configuration check.

```bash
python models/rq3/kv_benchmark.py run --model qwen --use-cache true \
  --input /path/to/local_data/inputs/codesum_python_sample_30.jsonl --dry-run
```

For actual benchmarking supply `--model-path` and an independent output location. The Llama-2 CUSA runner uses `MODEL_DIR`, `INPUT_DIR` and `OUTPUT_DIR`. Follow the individual diffusion runners for their file flags.
