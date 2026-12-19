#!/usr/bin/env python3
"""Read-only input audit; standard library only. See README.md for assumptions.

python recalculate_efficiency.py --input-root metrics_efficiency
Use per-sample forward_trace=[{q_len,kv_len,logits_len?,count?},...] to replace
assumed schedules with recorded forward shapes. Never infer actual NFE from S.
"""
import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read_jsonl(path):
    config, records = {}, []
    with path.open(encoding="utf-8-sig") as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if "experiment_config" in row:
                config.update(row["experiment_config"])
            else:
                row = dict(row)
                row["_line"] = line_number
                records.append(row)
    return config, records


def coefficients(profile):
    h, i, n, k, d, v = (profile[x] for x in ("H", "I", "layers", "kv_heads", "head_dim", "vocab"))
    # One multiplication and one addition count as two FLOPs.
    return 2*n*(2*h*h+2*h*k*d+3*h*i), 4*n*h, 2*h*v


def forward_cost(profile, q, kv, logits=None):
    if q < 0 or kv < q:
        raise ValueError("Invalid forward shape")
    a, b, c = coefficients(profile)
    return a*q+b*q*kv+c*(q if logits is None else logits)


def ar_cost(profile, prompt, output, cache):
    if output < 1:
        raise ValueError("No generated tokens; actual failed-run work unknown")
    if cache:
        return forward_cost(profile, prompt, prompt)+sum(
            forward_cost(profile, 1, prompt+t) for t in range(1, output))
    return sum(forward_cost(profile, prompt+t, prompt+t) for t in range(output))


def stable_fixed_schedule(profile, prompt, canvas, steps, block, output=None, terminal_commit=True):
    """Conditional schedule: fixed transfers, no threshold/EOS early exit.

    Mirrors current published prompt alignment and skips zero-transfer passes.
    Includes one cache-commit forward per completed block, including last block.
    Optional output truncates at a recorded block boundary. terminal_commit=False
    skips the final cache write on an early EOS, as in the current public code.
    NOT a reconstruction of historical NFE; reject unsupported nominal settings.
    """
    if canvas % block or steps % (canvas//block):
        raise ValueError("S not divisible by canvas/block in published schedule")
    per_block = steps//(canvas//block)
    if per_block < 1:
        raise ValueError("Zero steps per block")
    sizes = [block]*(canvas//block)
    remainder = prompt % block
    if remainder:
        residual = block-remainder
        sizes = [residual]+sizes
        sizes[-1] = remainder
    start = prompt//block*block
    cost = forward_cost(profile, start, start) if start else 0
    generated = 0
    if output is not None and (output < 1 or output > canvas):
        raise ValueError("Output outside canvas")
    boundaries=[]
    for size in sizes:
        boundaries.append(size+(boundaries[-1] if boundaries else 0))
    if output is not None and output not in boundaries:
        raise ValueError("Output is not a recorded schedule block boundary")
    for size in sizes:
        generated += size
        end = prompt+generated
        early_terminal = output is not None and generated == output and output < canvas
        passes = min(size, per_block)+(0 if early_terminal and not terminal_commit else 1)
        cost += passes*forward_cost(profile, end-start, end)
        start = end
        if output is not None and generated == output:
            break
    return cost


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def mean(values):
    return statistics.mean(values) if values else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, help="Original diffusion logs with config headers")
    parser.add_argument("--output-dir", type=Path, default=HERE/"results")
    parser.add_argument("--profiles", type=Path, default=HERE/"model_profiles.json")
    parser.add_argument("--reference", type=Path, default=HERE/"previous_workbook_snapshot.json")
    args = parser.parse_args()
    root = args.input_root.resolve()
    raw = (args.raw_root or root.parent/"result").resolve()
    out = args.output_dir.resolve()
    if out == root or root in out.parents:
        raise ValueError("Output must be outside the input tree")
    profiles = json.loads(args.profiles.read_text(encoding="utf-8"))
    reference = json.loads(args.reference.read_text(encoding="utf-8")) if args.reference.exists() else {}
    ref_rows = {(r["model"],r["cache"],r["sample_id"]):r for r in reference.get("ar_samples",[])}
    out.mkdir(parents=True, exist_ok=True)
    details, summary, provenance = [], [], []
    for path in sorted(root.rglob("*.jsonl")):
        rel = path.relative_to(root)
        model = rel.parts[0]
        if model not in profiles:
            raise ValueError(f"Unknown model: {model}")
        profile = profiles[model]
        config, rows = read_jsonl(path)
        if path.stem.endswith("_metrics"):
            raw_path = raw/model/(path.name.replace("_metrics.jsonl", ".jsonl"))
            if raw_path.exists():
                raw_config, raw_rows = read_jsonl(raw_path)
                if len(raw_rows) != len(rows) or any(
                    any(a.get(k) != b.get(k) for k in ("repo","input_token_count","output_token_count","generation_time"))
                    for a,b in zip(rows,raw_rows)):
                    raise ValueError(f"Raw/metrics mismatch: {rel}")
                config = {**raw_config, **config}
                provenance.append({"file": str(raw_path), "sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest()})
        provenance.append({"file": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        file_details = []
        for row in rows:
            result = {"model": model,"file":str(rel),"line":row["_line"],"status":"", "note":""}
            try:
                p, o = row["input_token_count"], row["output_token_count"]
                if not isinstance(p,int) or not isinstance(o,int) or p<1 or o<1 or row.get("generation_error"):
                    raise ValueError("Invalid or failed sample; work not reconstructable")
                t = row.get("generation_time")
                result.update(input_tokens=p, output_tokens=o, seconds=t,
                              tokens_per_second=o/t if t and t>0 else None)
                steps = row.get("diffusion_steps", config.get("diffusion_steps"))
                old = row.get("FLOPs(TFLOPs)")
                result["previous_metrics_tflops"] = old
                if steps:
                    legacy = 2*8e9*(p+o)*steps/1e12
                    result["legacy_2P_tflops"] = legacy
                    result["legacy_minus_stored"] = legacy-old if old is not None else None
                trace = row.get("forward_trace")
                if trace:
                    value = sum(forward_cost(profile,x["q_len"],x["kv_len"],x.get("logits_len"))*x.get("count",1) for x in trace)/1e12
                    result.update(unified_tflops=value,status="recorded_forward_shapes")
                elif profile["family"] == "ar":
                    cache = config.get("use_cache")
                    if not isinstance(cache,bool):
                        raise ValueError("Missing explicit AR use_cache")
                    value = ar_cost(profile,p,o,cache)/1e12
                    result.update(unified_tflops=value,status="ar_schedule_reconstructed",cache="on" if cache else "off")
                    key=(config["model"],result["cache"],row.get("_benchmark_sample_key"))
                    if key in ref_rows:
                        r=ref_rows[key]
                        if (r["input"],r["output"]) != (p,o):
                            raise ValueError("Workbook token counts differ")
                        result.update(previous_workbook_tflops=r["tflops"], workbook_difference=value-r["tflops"])
                else:
                    canvas = config.get("max_new_tokens")
                    if not isinstance(canvas,int) or not steps:
                        raise ValueError("Missing canvas length or diffusion steps")
                    result.update(canvas_tokens=canvas,steps=steps)
                    if profile["family"] == "llada":
                        value = steps*forward_cost(profile,p+canvas,p+canvas)/1e12
                        result.update(unified_tflops=value,status="conditional_full_sequence_S_forwards",
                                      note="Assumes S full-canvas forwards, no CFG or reuse; actual trace unavailable")
                    else:
                        result.update(status="stable_actual_trace_missing",
                                      note="No verified historical block pass counts; scenario is not an actual recomputation")
                        block=config.get("block_length")
                        if not isinstance(block,int) or block<1:
                            raise ValueError("Missing block_length")
                        result["block_length"]=block
                        try:
                            result["stable_fixed_schedule_scenario_tflops"] = stable_fixed_schedule(profile,p,canvas,steps,block)/1e12
                            result["stable_output_aware_commit_scenario_tflops"] = stable_fixed_schedule(profile,p,canvas,steps,block,o,True)/1e12
                            result["stable_output_aware_no_eos_commit_scenario_tflops"] = stable_fixed_schedule(profile,p,canvas,steps,block,o,False)/1e12
                        except ValueError as e:
                            result["note"] += "; scenario unavailable: "+str(e)
                if result.get("unified_tflops") is not None and old is not None:
                    result["unified_minus_metrics"]=result["unified_tflops"]-old
            except (ValueError,KeyError,TypeError) as e:
                result.update(status="unavailable",note=str(e))
            file_details.append(result)
        details.extend(file_details)
        s={"model":model,"file":str(rel),"samples":len(file_details),
           "statuses":";".join(sorted({r["status"] for r in file_details}))}
        for field in ["input_tokens","output_tokens","seconds","tokens_per_second","previous_metrics_tflops","legacy_2P_tflops","unified_tflops","stable_fixed_schedule_scenario_tflops","stable_output_aware_commit_scenario_tflops","stable_output_aware_no_eos_commit_scenario_tflops","previous_workbook_tflops","workbook_difference"]:
            vals=[r[field] for r in file_details if r.get(field) is not None]
            s["mean_"+field]=mean(vals)
            if field=="unified_tflops": s["unified_count"]=len(vals)
        valid=[r for r in file_details if r.get("seconds",0) and r["seconds"]>0 and r.get("output_tokens") is not None]
        s["corpus_tokens_per_second"]=sum(r["output_tokens"] for r in valid)/sum(r["seconds"] for r in valid) if valid else None
        errors=[abs(r["workbook_difference"]) for r in file_details if r.get("workbook_difference") is not None]
        s["workbook_matched_samples"]=len(errors)
        s["max_abs_workbook_difference"]=max(errors) if errors else None
        summary.append(s)
    baseline=[]
    for s in summary:
        if not (Path(s["file"]).name in ("baseline_metrics.jsonl","result.jsonl")): continue
        cache="on" if "cache_on" in s["file"] else "off" if "cache_off" in s["file"] else "diffusion"
        old=next((r["tflops"] for r in reference.get("baselines",[]) if r["folder"]==s["model"] and r["cache"]==cache),None)
        new=s["mean_unified_tflops"]
        baseline.append({"model":s["model"],"cache":cache,"status":s["statuses"],"old_paper_tflops":old,
                         "stored_metrics_tflops":s["mean_previous_metrics_tflops"],"unified_tflops":new,
                         "difference":new-old if new is not None and old is not None else None,
                         "difference_percent":100*(new/old-1) if new is not None and old else None,
                         "stable_scenario_only_tflops":s["mean_stable_fixed_schedule_scenario_tflops"],
                         "stable_output_aware_commit_scenario_tflops":s["mean_stable_output_aware_commit_scenario_tflops"],
                         "stable_output_aware_no_eos_commit_scenario_tflops":s["mean_stable_output_aware_no_eos_commit_scenario_tflops"],
                         "mean_tokens_per_second":s["mean_tokens_per_second"],"corpus_tokens_per_second":s["corpus_tokens_per_second"]})
    write_csv(out/"per_sample.csv",details)
    write_csv(out/"per_file.csv",summary)
    write_csv(out/"baseline_comparison.csv",baseline)
    (out/"input_manifest.json").write_text(json.dumps(provenance,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"files":len(summary),"samples":len(details),"status_counts":{k:sum(r["status"]==k for r in details) for k in sorted({r["status"] for r in details})},"baselines":baseline},ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
