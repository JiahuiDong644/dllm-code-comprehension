import os
import json
import torch
import signal
import time
import argparse
from pathlib import Path
from transformers import AutoModel, AutoTokenizer


# ==========================
# Config
# # ==========================

MODEL_PATH = os.environ["MODEL_DIR"]
LOCAL_FILES_ONLY = True
MODEL_NAME = "dream-v0-instruct-7b"
TIMEOUT_SECONDS = 60000
TOP_P = 0.95


def _map_remask_strategy(strategy):
    if strategy == "random":
        return "origin"
    elif strategy == "entropy":
        return "entropy"
    else:
        raise ValueError("remask_strategy must be 'random' or 'entropy'")


# ==========================
# Timeout Control
# ==========================
class TimeoutException(Exception):
    pass

def timeout_handler(signum, frame):
    raise TimeoutException("Generation timed out")


# ==========================
# Dream Model Wrapper
# ==========================
class DreamGenerator:

    def __init__(self, gpu_id, max_new_tokens, diffusion_steps, remask_strategy, block_length, temperature):
        self.max_new_tokens = max_new_tokens
        self.diffusion_steps = diffusion_steps
        self.remask_strategy = remask_strategy
        self.block_length = block_length
        self.temperature = temperature

        self.device = f"cuda:{gpu_id}"
        torch.cuda.set_device(gpu_id)

        print(f"Loading Dream-v0-Instruct-7B model on {self.device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_PATH, trust_remote_code=True, local_files_only=LOCAL_FILES_ONLY
        )
        self.model = AutoModel.from_pretrained(
            MODEL_PATH, torch_dtype=torch.bfloat16,
            trust_remote_code=True, local_files_only=LOCAL_FILES_ONLY
        ).to(self.device).eval()
        print(f"Model loaded successfully on {self.device}.\n")

    def generate(self, prompt_text: str, max_new_tokens=None):
        # 直接将输入的 prompt 作为 user 消息
        messages = [{"role": "user", "content": prompt_text}]

        inputs = self.tokenizer.apply_chat_template(
            messages,
            return_tensors="pt",
            return_dict=True,
            add_generation_prompt=True,
            truncation=False  #改为 False：关闭自动截断，强行保留全部输入
        )

        input_ids = inputs.input_ids.to(self.device)
        attention_mask = inputs.attention_mask.to(self.device)
        input_token_count = input_ids.shape[1]

        signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(TIMEOUT_SECONDS)

        try:
            effective_max_new_tokens = (
                max_new_tokens
                if max_new_tokens is not None and max_new_tokens > 0
                else self.max_new_tokens
            )

            with torch.no_grad():
                output = self.model.diffusion_generate(
                    input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=effective_max_new_tokens,
                    output_history=False,
                    return_dict_in_generate=True,
                    steps=self.diffusion_steps,
                    temperature=self.temperature,
                    top_p=TOP_P,
                    alg=_map_remask_strategy(self.remask_strategy),
                )

            generated_token_ids = output.sequences[0][len(input_ids[0]):]

            output_token_count = len(generated_token_ids)

            generation = self.tokenizer.decode(
                generated_token_ids.tolist(),
                skip_special_tokens=True,
            ).replace("<|endoftext|>", "")

            del output
            del generated_token_ids

            del input_ids
            del attention_mask

            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

            return generation.strip(), input_token_count, output_token_count

        except TimeoutException:
            print("⚠️ Generation timed out.")
            return "GENERATION_TIMEOUT", input_token_count, 0
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print(f"❌ CUDA Out of Memory! Input length: {input_token_count}")
                torch.cuda.empty_cache()
                return "GENERATION_OOM", input_token_count, 0
            else:
                print("⚠️ Generation error:", e)
                return "GENERATION_ERROR", input_token_count, 0
        except Exception as e:
            print("⚠️ Generation error:", e)
            return "GENERATION_ERROR", input_token_count, 0
        finally:
            signal.alarm(0)


# ==========================
# Experiment Runner
# ==========================
def run_experiment(input_file, output_file, gpu_id, max_new_tokens, diffusion_steps,
                   remask_strategy, block_length, temperature):

    input_file = Path(input_file)
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    if not input_file.exists():
        print(f"⚠️ Input file not found: {input_file}")
        return

    # 1. 读取输入 JSON 文件
    with open(input_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        samples = [data]
    elif isinstance(data, list):
        samples = data
    else:
        print(f"⚠️ Invalid format in {input_file}")
        return

    # 2. 读取已有输出文件以支持断点续传 (检查已存在的 id)
    processed_data = []
    processed_ids = set()
    if output_file.exists():
        try:
            with open(output_file, "r", encoding="utf-8") as f:
                processed_data = json.load(f)
                if isinstance(processed_data, list):
                    for item in processed_data:
                        if "id" in item:
                            processed_ids.add(item["id"])
        except Exception as e:
            print(f"⚠️ Could not load existing output file for resume: {e}")
            processed_data = []

    total_samples = len(samples)
    print(f"\n{'='*60}")
    print(f"Model: {MODEL_NAME}")
    print(f"Processing File: {input_file.name}")
    print(f"Total samples: {total_samples}")
    print(f"Already processed: {len(processed_ids)}")
    print(f"{'='*60}\n")

    if len(processed_ids) >= total_samples:
        print(f"✅ All samples in {input_file.name} already processed, skipping...")
        return

    # 实例化模型生成器
    generator = DreamGenerator(gpu_id, max_new_tokens, diffusion_steps, remask_strategy, block_length, temperature)

    for idx, sample in enumerate(samples):
        sample_id = sample.get("id", f"idx_{idx}")
        if sample_id in processed_ids:
            continue

        # 直接提取样本中的 prompt 字段
        prompt_text = sample.get("prompt", "")
        if not prompt_text.strip():
            print(f"[{idx+1}/{total_samples}] ⚠️ Empty prompt for id={sample_id}, skipping.")
            continue

        ans_length_value = sample.get("ans_length")
        try:
            sample_max_new_tokens = int(ans_length_value)
            if sample_max_new_tokens <= 0:
                raise ValueError
        except (TypeError, ValueError):
            sample_max_new_tokens = max_new_tokens
            print(
                f"[{idx+1}/{total_samples}] Warning: invalid ans_length for "
                f"id={sample_id}; falling back to {max_new_tokens}."
            )

        print(
            f"[{idx+1}/{total_samples}] Processing id={sample_id} | "
            f"max_new_tokens={sample_max_new_tokens}"
        )

        start_time = time.time()
        generated_msg, input_token_count, output_token_count = generator.generate(
            prompt_text,
            max_new_tokens=sample_max_new_tokens,
        )
        duration = time.time() - start_time

        # 构造并存入结果字段
        result_sample = sample.copy()
        result_sample["generated_msg"] = generated_msg
        result_sample["generation_time"] = duration
        result_sample["input_token_count"] = input_token_count
        result_sample["output_token_count"] = output_token_count

        processed_data.append(result_sample)
        processed_ids.add(sample_id)

        # 实时保存更新到 JSON 文件（防止程序意外中断丢数据）
        with open(output_file, "w", encoding="utf-8") as fout:
            json.dump(processed_data, fout, ensure_ascii=False, indent=2)

        print(f"→ Done in {duration:.2f}s | Tokens: {input_token_count}->{output_token_count}")
        print(f"→ Generated: {generated_msg[:100]}{'...' if len(generated_msg) > 100 else ''}\n")

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ==========================
# Entry
# ==========================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", type=str, required=True,
                        help="Input json file path")
    parser.add_argument("--output_file", type=str, required=True,
                        help="Output json file path")
    parser.add_argument("--gpu_id", type=int, default=0,
                        help="Which GPU to use (0-3). Default: 0")
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--diffusion_steps", type=int, default=128)
    parser.add_argument("--remask_strategy", type=str, default="entropy")
    parser.add_argument("--block_length", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()

    print("=" * 60)
    print(f"Model: {MODEL_NAME}")
    print(f"Input file      = {args.input_file}")
    print(f"Output file     = {args.output_file}")
    print(f"gpu_id          = {args.gpu_id}")
    print(f"max_new_tokens  = {args.max_new_tokens}")
    print(f"diffusion_steps = {args.diffusion_steps}")
    print(f"remask_strategy = {args.remask_strategy}")
    print(f"block_length    = {args.block_length}")
    print(f"temperature     = {args.temperature}")
    print("=" * 60)

    run_experiment(
        input_file=args.input_file,
        output_file=args.output_file,
        gpu_id=args.gpu_id,
        max_new_tokens=args.max_new_tokens,
        diffusion_steps=args.diffusion_steps,
        remask_strategy=args.remask_strategy,
        block_length=args.block_length,
        temperature=args.temperature,
    )
