import os
import json
import torch
import signal
import time
import argparse
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer


# ==========================
# Config
# ==========================
MODEL_PATH = os.environ["MODEL_DIR"]
# 【改动1】删除全局 DEVICE = "cuda"，改由命令行参数 --gpu_id 传入
LOCAL_FILES_ONLY = True
MODEL_NAME = "Stable-DiffCoder-8B-Instruct"
INPUT_MAX_LENGTH = 4096
TIMEOUT_SECONDS = 600
SHIFT = False
THRESHOLD = None


# ==========================
# Timeout Control
# ==========================
class TimeoutException(Exception):
    pass

def timeout_handler(signum, frame):
    raise TimeoutException("Generation timed out")


# ==========================
# Stable-DiffCoder Generator
# ==========================
class StableDiffCoderGenerator:

    # 【改动2】__init__ 新增 gpu_id 参数（放在第一位）
    def __init__(self, gpu_id, max_new_tokens, diffusion_steps, remask_strategy, block_length, temperature):
        self.max_new_tokens = max_new_tokens
        self.diffusion_steps = diffusion_steps
        self.remask_strategy = remask_strategy
        self.block_length = block_length
        self.temperature = temperature

        # 【改动3】用 gpu_id 构造具体设备字符串，如 "cuda:0" / "cuda:1"
        self.device = f"cuda:{gpu_id}"

        # 【改动4】显式设置当前进程的默认 CUDA 设备，防止内部操作偷用 GPU 0
        torch.cuda.set_device(gpu_id)

        print(f"Loading Stable-DiffCoder-8B-Instruct model on {self.device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_PATH, trust_remote_code=True, local_files_only=LOCAL_FILES_ONLY
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH, torch_dtype=torch.bfloat16,
            trust_remote_code=True, local_files_only=LOCAL_FILES_ONLY
        # 【改动5】.to(DEVICE) → .to(self.device)
        ).to(self.device).eval()
        print(f"Model loaded successfully on {self.device}.\n")

    def build_prompt(self, diff: str) -> str:
        example_diff = (
            "mmm a / tornado / locks . py <nl> ppp b / tornado / locks . py <nl> "
            "__all__ = [ ' Condition ' , ' Event ' , ' Semaphore ' ] <nl> "
            "- class _ContextManagerFuture ( Future ) : <nl> "
            "+ class _ReleasingContextManager ( object ) : <nl> "
            "- def __init__ ( self , wrapped , exit_callback ) : <nl> "
            "+ def __init__ ( self , obj ) : <nl> "
            "+ self . _obj = obj <nl> "
            "+ def __enter__ ( self ) : pass <nl> "
            "+ def __exit__ ( self , exc_type , exc_val , exc_tb ) : <nl> "
            "+ self . _obj . release ( ) <nl> "
            "def acquire ( self , timeout = None ) : <nl> "
            "- future = gen . _null_future <nl> "
            "+ future = Future ( ) <nl> "
            "+ future . set_result ( _ReleasingContextManager ( self ) ) <nl> "
            "- return _ContextManagerFuture ( future , self . release ) <nl> "
            "+ return future <nl>"
        )
        example_msg = "Simpler code for Semaphore . acquire ( ) as a context manager ."

        prompt = (
            f"{example_diff}\n"
            f"Commit message: {example_msg}\n"
            f"\n"
            f"{diff}\n"
            f"You are a programmer who makes the above code changes. "
            f"Please write a one-line commit message for the above code change.\n"
            f"Commit message:"
        )

        return prompt

    def generate(self, diff: str):
        prompt = self.build_prompt(diff)

        inputs = self.tokenizer(
            prompt, return_tensors="pt", truncation=True,
            max_length=INPUT_MAX_LENGTH
        )

        # 【改动6】.to(DEVICE) → .to(self.device)
        input_ids = inputs.input_ids.to(self.device)
        input_token_count = input_ids.shape[1]

        signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(TIMEOUT_SECONDS)

        try:
            with torch.no_grad():
                out = self.model.generate(
                    input_ids,
                    steps=self.diffusion_steps,
                    gen_length=self.max_new_tokens,
                    block_length=self.block_length,
                    temperature=self.temperature,
                    remasking=self.remask_strategy,
                    tokenizer=self.tokenizer,
                    shift=SHIFT,
                    threshold=THRESHOLD,
                    eos_id=self.tokenizer.eos_token_id,
                )

            signal.alarm(0)
            generated_token_ids = out[0][input_ids.shape[1]:]
            output_token_count = len(generated_token_ids)
            generation = self.tokenizer.decode(
                generated_token_ids.tolist(), skip_special_tokens=True
            ).strip()

            for stop_token in ["<|im_end|>", "<|endoftext|>"]:
                if stop_token in generation:
                    generation = generation.split(stop_token)[0]

            return generation.strip(), input_token_count, output_token_count

        except TimeoutException:
            print("⚠️ Generation timed out.")
            return "GENERATION_TIMEOUT", input_token_count, 0
        except Exception as e:
            import traceback
            traceback.print_exc()
            return "GENERATION_ERROR", input_token_count, 0
        finally:
            signal.alarm(0)


# ==========================
# Experiment Runner
# ==========================
# 【改动7】新增 gpu_id 参数并透传给 StableDiffCoderGenerator
def run_experiment(input_path, output_path, gpu_id, max_new_tokens, diffusion_steps,
                   remask_strategy, block_length, temperature):

    # 【改动8】构造 generator 时传入 gpu_id
    generator = StableDiffCoderGenerator(gpu_id, max_new_tokens, diffusion_steps, remask_strategy, block_length, temperature)

    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    experiment_config = {
        "model": MODEL_NAME,
        "gpu_id": gpu_id,
        "max_new_tokens": max_new_tokens,
        "diffusion_steps": diffusion_steps,
        "remask_strategy": remask_strategy,
        "block_length": block_length,
        "temperature": temperature,
    }

    processed_ids = set()
    if output_path.exists():
        with open(output_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    data = json.loads(line)
                    if "diff_id" in data:
                        processed_ids.add(data["diff_id"])
                except json.JSONDecodeError:
                    continue

    total = sum(1 for _ in open(input_path, "r", encoding="utf-8"))
    file_exists = output_path.exists()

    print(f"Total samples: {total}")
    print(f"Processed so far: {len(processed_ids)}")

    with open(input_path, "r", encoding="utf-8") as fin, \
         open(output_path, "a", encoding="utf-8") as fout:

        if not file_exists:
            fout.write(json.dumps({"experiment_config": experiment_config}, ensure_ascii=False) + "\n")
            fout.flush()

        for idx, line in enumerate(fin):
            try:
                sample = json.loads(line)
            except json.JSONDecodeError:
                continue

            diff_id = sample.get("diff_id", f"idx_{idx}")
            if diff_id in processed_ids:
                continue

            print(f"[{idx+1}/{total}] Processing diff_id={diff_id}")
            diff = sample.get("perturbed_code", "")
            if not diff:
                print("⚠️ Empty diff, skipping.")
                continue

            start_time = time.time()
            generated_msg, input_token_count, output_token_count = generator.generate(diff)
            duration = time.time() - start_time

            sample["generated_msg"] = generated_msg
            sample["generation_time"] = duration
            sample["input_token_count"] = input_token_count
            sample["output_token_count"] = output_token_count

            fout.write(json.dumps(sample, ensure_ascii=False) + "\n")
            fout.flush()

            print(f"→ Done in {duration:.2f}s | Tokens: {input_token_count}->{output_token_count}")
            print(f"→ Generated: {generated_msg}\n")


# ==========================
# Entry
# ==========================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_path", type=str, required=True)
    parser.add_argument("--output_path", type=str, required=True)
    # 【改动9】新增 --gpu_id 参数，默认 0
    parser.add_argument("--gpu_id", type=int, default=0,
                        help="Which GPU to use (0-3). Default: 0")
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--diffusion_steps", type=int, default=128)
    parser.add_argument("--remask_strategy", type=str, default="entropy")
    parser.add_argument("--block_length", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()

    print("=" * 50)
    print(f"Model: {MODEL_NAME}")
    print(f"gpu_id           = {args.gpu_id}")
    print(f"max_new_tokens   = {args.max_new_tokens}")
    print(f"diffusion_steps  = {args.diffusion_steps}")
    print(f"remask_strategy  = {args.remask_strategy}")
    print(f"block_length     = {args.block_length}")
    print(f"temperature      = {args.temperature}")
    print("=" * 50)

    run_experiment(
        input_path=args.input_path,
        output_path=args.output_path,
        gpu_id=args.gpu_id,             # 【改动10】透传给 run_experiment
        max_new_tokens=args.max_new_tokens,
        diffusion_steps=args.diffusion_steps,
        remask_strategy=args.remask_strategy,
        block_length=args.block_length,
        temperature=args.temperature,
    )
