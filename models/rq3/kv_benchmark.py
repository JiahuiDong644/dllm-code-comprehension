#!/usr/bin/env python3
"""Benchmark AR LLMs with KV cache explicitly enabled or disabled.

The ``config``, ``prompt`` and ``run --dry-run`` paths do not import PyTorch,
which makes it possible to audit the protocol before moving the script to the
GPU server.  Actual results are stored as JSONL: one experiment-config record
followed by one record per sample.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any


MODELS = {
    "deepseek": {
        "name": "DeepSeek-R1-Distill-Llama-8B",
        "default_path": "models/DeepSeek-R1-Distill-Llama-8B",
    },
    "qwen": {
        "name": "Qwen3-8B",
        "default_path": "models/Qwen3-8B",
    },
}

DEFAULT_MAX_NEW_TOKENS = 256
DEFAULT_INPUT_MAX_LENGTH = 4096


def parse_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise argparse.ArgumentTypeError("expected true/false")


def build_prompt(code: str) -> str:
    return (
        "You are a programmer who wrote the following code. "
        "Write a one-line summary comment describing what the code does. "
        "Return only the summary, without analysis or formatting.\n\n"
        f"{code}\n\nCode summary:"
    )


def build_generation_kwargs(use_cache: bool, max_new_tokens: int, pad_token_id: int | None) -> dict[str, Any]:
    """Return the generation controls that must be identical across cache modes."""
    return {
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "use_cache": use_cache,
        "pad_token_id": pad_token_id,
    }


def build_config(args: argparse.Namespace) -> dict[str, Any]:
    spec = MODELS[args.model]
    return {
        "model": spec["name"],
        "model_path": args.model_path or spec["default_path"],
        "family": "ar",
        "gpu_id": getattr(args, "gpu_id", 0),
        "max_new_tokens": args.max_new_tokens,
        "input_max_length": args.input_max_length,
        "temperature": 0.0,
        "do_sample": False,
        "prompting": "zero-shot",
        "use_cache": args.use_cache,
        "qwen_thinking": False,
        "dtype": getattr(args, "dtype", "float16"),
        "timing": "cuda_synchronize+perf_counter",
        "throughput_numerator": "generated_tokens",
        "sample_count_target": 30,
        "seed": getattr(args, "seed", 42),
    }


def default_output_path(args: argparse.Namespace) -> Path:
    spec = MODELS[args.model]
    cache_dir = "cache_on" if args.use_cache else "cache_off"
    model_dir = spec["name"].replace("/", "_")
    return Path(args.output_root) / model_dir / cache_dir / "result.jsonl"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at {path}:{line_number}: {exc}") from exc
    return records


def sample_key(record: dict[str, Any], index: int) -> str:
    if record.get("diff_id") is not None:
        return f"diff_id:{record['diff_id']}"
    identity = {
        "repo": record.get("repo"),
        "path": record.get("path"),
        "func_name": record.get("func_name"),
        "sha": record.get("sha"),
        "code": record.get("perturbed_code", record.get("code", "")),
        "index": index,
    }
    payload = json.dumps(identity, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def encode_prompt(tokenizer, model_key: str, prompt: str, device, input_max_length: int):
    import torch

    messages = [{"role": "user", "content": prompt}]
    kwargs: dict[str, Any] = {
        "add_generation_prompt": True,
        "tokenize": True,
        "return_tensors": "pt",
        "return_dict": True,
        "truncation": True,
        "max_length": input_max_length,
    }
    if model_key == "qwen":
        # Qwen3 exposes this switch through its chat template.  Keeping it off
        # prevents hidden reasoning tokens from dominating this short task.
        kwargs["enable_thinking"] = False
    encoded = tokenizer.apply_chat_template(messages, **kwargs)
    if isinstance(encoded, torch.Tensor):
        return {"input_ids": encoded.to(device)}
    return {key: value.to(device) for key, value in encoded.items() if hasattr(value, "to")}


def clean_generation(text: str) -> str:
    text = text.replace("Ġ", " ").replace("Ċ", "\n").replace("ĉ", "\t").replace("▁", " ")
    if "</think>" in text.lower():
        text = re.split(r"</think>", text, flags=re.IGNORECASE)[-1]
    text = re.sub(r"<(think|analysis|reasoning)>.*?</\1>", "", text, flags=re.DOTALL | re.IGNORECASE)
    return " ".join(text.split()).strip()


def important_config(config: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "model",
        "model_path",
        "max_new_tokens",
        "input_max_length",
        "temperature",
        "do_sample",
        "prompting",
        "use_cache",
        "qwen_thinking",
        "dtype",
        "timing",
    )
    return {key: config.get(key) for key in keys}


def prepare_output(path: Path, config: dict[str, Any], overwrite: bool) -> tuple[str, set[str]]:
    path.parent.mkdir(parents=True, exist_ok=True)
    if overwrite or not path.exists():
        return "w", set()

    existing = read_jsonl(path)
    if not existing or "experiment_config" not in existing[0]:
        raise ValueError(f"{path} does not start with an experiment_config record; use --overwrite")
    previous_config = existing[0]["experiment_config"]
    if important_config(previous_config) != important_config(config):
        raise ValueError(
            "existing output uses a different configuration; choose another output path or pass --overwrite\n"
            f"existing={important_config(previous_config)}\ncurrent={important_config(config)}"
        )
    processed = {
        row["_benchmark_sample_key"]
        for row in existing[1:]
        if row.get("_benchmark_sample_key") and not row.get("generation_error")
    }
    return "a", processed


def run_benchmark(args: argparse.Namespace) -> None:
    input_path = Path(args.input)
    if not input_path.is_file():
        raise FileNotFoundError(f"input JSONL not found: {input_path}")
    records = read_jsonl(input_path)
    output_path = Path(args.output) if args.output else default_output_path(args)
    config = build_config(args)

    if args.dry_run:
        print(
            json.dumps(
                {
                    "input_path": str(input_path),
                    "output_path": str(output_path),
                    "sample_count": len(records),
                    "experiment_config": config,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device(f"cuda:{args.gpu_id}")
    torch.cuda.set_device(args.gpu_id)
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16}[args.dtype]

    model_path = config["model_path"]
    print(f"Loading {config['model']} from {model_path} on {device}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        local_files_only=args.local_files_only,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        trust_remote_code=True,
        local_files_only=args.local_files_only,
        low_cpu_mem_usage=True,
    ).to(device).eval()
    model.config.use_cache = args.use_cache
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.use_cache = args.use_cache

    mode, processed = prepare_output(output_path, config, args.overwrite)
    print(
        f"Running {len(records)} samples with use_cache={args.use_cache}; "
        f"resuming after {len(processed)} completed samples.",
        flush=True,
    )
    with output_path.open(mode, encoding="utf-8") as handle:
        if mode == "w":
            handle.write(json.dumps({"experiment_config": config}, ensure_ascii=False) + "\n")
            handle.flush()

        for index, record in enumerate(records):
            key = sample_key(record, index)
            if key in processed:
                continue

            code = record.get("perturbed_code", record.get("code", ""))
            if not code:
                print(f"[{index + 1}/{len(records)}] empty code; recording error", flush=True)
                saved = dict(record)
                saved.update({
                    "_benchmark_sample_key": key,
                    "generated_msg": "GENERATION_ERROR",
                    "generation_error": "empty code",
                    "generation_time": 0.0,
                    "input_token_count": 0,
                    "output_token_count": 0,
                    "throughput_tokens_per_second": None,
                    "peak_gpu_memory_gib": None,
                })
                handle.write(json.dumps(saved, ensure_ascii=False) + "\n")
                handle.flush()
                continue

            prompt = build_prompt(code)
            model_inputs = encode_prompt(tokenizer, args.model, prompt, device, args.input_max_length)
            input_ids = model_inputs["input_ids"]
            input_count = int(input_ids.shape[1])
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
            started = time.perf_counter()
            error: str | None = None
            generated_ids = None
            try:
                with torch.inference_mode():
                    output = model.generate(
                        **model_inputs,
                        **build_generation_kwargs(
                            args.use_cache,
                            args.max_new_tokens,
                            tokenizer.eos_token_id,
                        ),
                    )
                torch.cuda.synchronize(device)
                elapsed = time.perf_counter() - started
                generated_ids = output[0, input_count:]
                output_count = int(generated_ids.shape[0])
                raw_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
                generated_msg = clean_generation(raw_text) or " ".join(raw_text.split()).strip()
            except Exception as exc:  # Record the failed sample so it can be diagnosed.
                torch.cuda.synchronize(device)
                elapsed = time.perf_counter() - started
                output_count = 0
                generated_msg = "GENERATION_ERROR"
                error = f"{type(exc).__name__}: {exc}"

            peak_memory = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            throughput = output_count / elapsed if elapsed > 0 and output_count else None
            saved = dict(record)
            saved.update({
                "_benchmark_sample_key": key,
                "generated_msg": generated_msg,
                "generation_error": error,
                "generation_time": elapsed,
                "input_token_count": input_count,
                "output_token_count": output_count,
                "throughput_tokens_per_second": throughput,
                "peak_gpu_memory_gib": peak_memory,
            })
            handle.write(json.dumps(saved, ensure_ascii=False) + "\n")
            handle.flush()
            print(
                f"[{index + 1}/{len(records)}] input={input_count}, output={output_count}, "
                f"time={elapsed:.3f}s, throughput={throughput or 0:.3f} tokens/s"
                + (f", ERROR={error}" if error else ""),
                flush=True,
            )

    print(f"Saved: {output_path}", flush=True)


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", required=True, choices=sorted(MODELS))
    parser.add_argument("--model-path")
    parser.add_argument("--use-cache", required=True, type=parse_bool)
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--input-max-length", type=int, default=DEFAULT_INPUT_MAX_LENGTH)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    config_parser = subparsers.add_parser("config", help="print the resolved experiment configuration")
    add_common_arguments(config_parser)

    prompt_parser = subparsers.add_parser("prompt", help="print the zero-shot prompt")
    prompt_parser.add_argument("--code", required=True)

    run_parser = subparsers.add_parser("run", help="run the benchmark")
    add_common_arguments(run_parser)
    run_parser.add_argument("--input", required=True)
    run_parser.add_argument("--output")
    run_parser.add_argument("--output-root", default="result_ar_kv")
    run_parser.add_argument("--gpu-id", type=int, default=0)
    run_parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    run_parser.add_argument("--seed", type=int, default=42)
    run_parser.add_argument("--local-files-only", action=argparse.BooleanOptionalAction, default=True)
    run_parser.add_argument("--overwrite", action="store_true")
    run_parser.add_argument("--dry-run", action="store_true")

    args = parser.parse_args()
    if args.command == "config":
        args.gpu_id = 0
        args.dtype = "float16"
        args.seed = 42
        print(json.dumps(build_config(args), indent=2, ensure_ascii=False))
    elif args.command == "prompt":
        print(build_prompt(args.code))
    else:
        run_benchmark(args)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
