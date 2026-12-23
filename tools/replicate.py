"""Inspect a replacement run or execute a GPU run with a trusted local model."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from metrics.common import ROOT, DATA, read, require

GENERATORS = {
    ("diffucoder_7b_cpgrpo", "CS"): ("diffucoder", "DiffuCoderGenerator"),
    ("codellama_7b_instruct_hf", "CMG"): ("codellama", "CodeLlamaGenerator"),
    ("dream_coder_v0_instruct_7b", "CMG"): ("dreamcoder", "DreamCoderGenerator"),
    ("dreamon_v0_7b", "CS"): ("dreamoncs", "DreamOnGenerator"),
    ("dreamon_v0_7b", "CMG"): ("dreamoncmg", "DreamOnGenerator"),
}


def plan(run_id):
    meta = {r["run_id"]: r for r in read(DATA / "replications.csv")}
    current = {r["run_id"]: r for r in read(DATA / "rq1_replacements.csv")}
    meta.update(current)
    require(run_id in meta, "Available run IDs: " + ", ".join(sorted(meta)))
    run = next(r for r in read(DATA / "runs.csv") if r["run_id"] == run_id)
    if run_id in current:
        prefix, cls = {
            "llada_1_5": ("llada_1_5", "LLaDA15Generator"),
            "stable_diffucoder_8b_instruct": ("Stable_DiffCoder_8B_Instruct", "StableDiffCoderGenerator"),
            "dream_coder_v0_instruct_7b": ("dream_coder_v0_instruct_7b", "DreamCoderGenerator"),
            "mercury-edit-2": ("mercury-edit-2", None),
        }[run["model"]]
        module = (f"models/rq1/{run['task'].lower()}/diffusion/{prefix}-{run['language']}.py"
                  if cls else f"models/rq1/cmg/api/{prefix}_commit_msg_{run['language']}_repeat3.py")
    else:
        module, cls = GENERATORS[run["model"], run["task"]]
    options = dict(max_new_tokens=int(run["max_new_tokens"]), temperature=float(run["temperature"]))
    if run["steps"]:
        options.update(diffusion_steps=int(run["steps"]), remask_strategy=run["remasking"],
                       block_length=int(run["block_length"]))
    stem = "codesum" if run["task"] == "CS" else "commitmsg"
    return dict(run_id=run_id, model=run["model"], generator=module, generator_class=cls,
                parameters=options, seed_base=int(meta[run_id]["seed_base"]) if cls else None,
                task=run["task"], language=run["language"],
                input_file=f"{stem}_{run['language']}_sample.jsonl")


def load_data(config, folder=None):
    task = config["task"]
    index = read(DATA / task.lower() / (config["language"] + ".csv"))
    if folder is None:
        path = DATA / task.lower() / (config["language"] + ".json")
        rows = json.loads(path.read_bytes())["samples"]
        require(len(rows) == len(index) == 400, "Expected exactly 400 examples")
        records = []
        for item, info in zip(rows, index):
            require(item["sample_id"] == info["sample_id"] and item["source_id"] == info["source_id"]
                    and hashlib.sha256(item["input"].encode()).hexdigest() == info["input_sha256"]
                    and hashlib.sha256(item["reference"].encode()).hexdigest() == info["reference_sha256"],
                    f"Input mismatch {info['sample_id']}")
            records.append(dict(sample_id=item["sample_id"], perturbed_code=item["input"]))
        return records
    source = folder / "inputs" / config["input_file"]
    records = [json.loads(s) for s in source.read_bytes().split(b"\n") if s.strip()]
    require(len(records) == len(index) == 400, "Expected exactly 400 examples")
    for i, (r, info) in enumerate(zip(records, index), 1):
        key = str(r["url" if task == "CS" else "diff_id"]).strip()
        reference = " ".join(r["docstring_tokens"]) if task == "CS" else r["msg"]
        require(key == info["source_id"] and
                hashlib.sha256(r["perturbed_code"].encode()).hexdigest() == info["input_sha256"] and
                hashlib.sha256(reference.encode()).hexdigest() == info["reference_sha256"],
                f"Mismatched input at position {i}")
    return records


def execute(cfg, records, model_path, output, gpu, limit):
    require((model_path / "config.json").is_file(), "Missing local config.json")
    require(not output.exists(), "Choose a fresh output file")
    os.environ["MODEL_DIR"] = str(model_path.resolve())
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    require(torch.cuda.is_available(), "Linux CUDA runtime required")
    src = (ROOT / cfg["generator"] if cfg["generator"].endswith(".py") else
           ROOT / "models" / "replications" / (cfg["generator"] + ".py"))
    spec = importlib.util.spec_from_file_location("generator", src)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    generator = getattr(module, cfg["generator_class"])(gpu_id=gpu, **cfg["parameters"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf8") as handle:
        print(json.dumps({"replication": cfg, "limit": limit}), file=handle)
        for i, item in enumerate(records[:limit], 1):
            seed = cfg["seed_base"] + i
            random.seed(seed)
            torch.manual_seed(seed)
            if "numpy" in sys.modules:
                sys.modules["numpy"].random.seed(seed)
            start = time.monotonic()
            value, nin, nout = generator.generate(item["perturbed_code"])
            result = dict(item, generated_msg=value, input_token_count=int(nin),
                          output_token_count=int(nout), sample_seed=seed,
                          generation_time=time.monotonic()-start)
            print(json.dumps(result, ensure_ascii=False), file=handle, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_id")
    p.add_argument("--data", type=Path, help="Extracted local_data directory")
    p.add_argument("--model-dir", type=Path)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--limit", type=int, default=400)
    p.add_argument("--output", type=Path)
    p.add_argument("--execute", action="store_true", help="Explicitly load and run the model")
    args = p.parse_args()
    config = plan(args.run_id)
    print(json.dumps(config, indent=2))
    if args.data or args.execute:
        examples = load_data(config, args.data)
        print("Input verification passed")
    if args.execute:
        if not config["generator_class"]:
            p.error("API runs support inspection only. See models/README.md for paid FIM generation.")
        if not (args.model_dir and args.output and 1 <= args.limit <= 400):
            p.error("--execute needs --model-dir, --output and a limit in 1..400")
        execute(config, examples, args.model_dir, args.output, args.gpu, args.limit)
