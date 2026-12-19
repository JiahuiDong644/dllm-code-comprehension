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
# ==========================
MODEL_PATH = os.environ["MODEL_DIR"]
# 【改动1】删除全局 DEVICE，改由命令行参数 --gpu_id 传入
# 原来是 DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# 现在由 gpu_id 动态构造，不再需要全局变量
LOCAL_FILES_ONLY = True
MODEL_NAME = "DreamOn-v0-7B"
INPUT_MAX_LENGTH = 4096
TIMEOUT_SECONDS = 600
TOP_P = 0.95
ALG_TEMP = 0
NUMBER_TRANSFER_TOKENS = 1


def _map_remask_strategy(strategy):
    if strategy == "random":
        # DreamOn calls its random/no-confidence-ranking algorithm "origin".
        return "origin"
    elif strategy in ("low_confidence", "entropy"):
        return "entropy"
    else:
        raise ValueError("remask_strategy must be 'random', 'entropy', or 'low_confidence'")


# ==========================
# Timeout Control
# ==========================
class TimeoutException(Exception):
    pass

def timeout_handler(signum, frame):
    raise TimeoutException("Generation timed out")


# ==========================
# DreamOn Generator
# ==========================
class DreamOnGenerator:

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

        print(f"Loading DreamOn-v0-7B model on {self.device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_PATH, trust_remote_code=True, local_files_only=LOCAL_FILES_ONLY
        )
        self.model = AutoModel.from_pretrained(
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
            max_length=INPUT_MAX_LENGTH - self.max_new_tokens
        )
        input_ids = inputs.input_ids
        input_ids_len = input_ids.shape[1]

        mask_part = torch.tensor([[self.tokenizer.mask_token_id] * self.max_new_tokens])
        # 【改动6】.to(DEVICE) → .to(self.device)
        # 这里是 DreamOn 特有的输入构造方式：先拼接 mask token，再移到 GPU
        input_ids = torch.cat((input_ids, mask_part), dim=-1).to(self.device)
        input_token_count = input_ids.shape[1]

        signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(TIMEOUT_SECONDS)

        try:
            with torch.no_grad():
                output = self.model.diffusion_generate(
                    input_ids,
                    max_new_tokens=self.max_new_tokens,
                    output_history=False,
                    steps=self.diffusion_steps,
                    temperature=self.temperature,
                    top_p=TOP_P,
                    alg=_map_remask_strategy(self.remask_strategy),
                    alg_temp=ALG_TEMP,
                    number_transfer_tokens=NUMBER_TRANSFER_TOKENS,
                    return_dict_in_generate=True,
                )

            signal.alarm(0)
            generated_token_ids = output.sequences[0][input_ids_len:]
            output_token_count = len(generated_token_ids)
            generation = self.tokenizer.decode(
                generated_token_ids.tolist(), skip_special_tokens=True
            ).strip()

            lines = [l.strip() for l in generation.split("\n") if l.strip()]
            if lines:
                generation = lines[0]

            return generation, input_token_count, output_token_count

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
# 【改动7】新增 gpu_id 参数并透传给 DreamOnGenerator
def run_experiment(input_path, output_path, gpu_id, max_new_tokens, diffusion_steps,
                   remask_strategy, block_length, temperature):

    # 【改动8】构造 generator 时传入 gpu_id
    generator = DreamOnGenerator(gpu_id, max_new_tokens, diffusion_steps, remask_strategy, block_length, temperature)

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
                    if ("diff_id" in data and
                            data.get("generated_msg") not in
                            {"GENERATION_ERROR", "GENERATION_TIMEOUT"}):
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
            # 注意：DreamOn 取的是 "diff" 字段，不是 "perturbed_code"，保持原样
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
    parser.add_argument(
        "--remask_strategy", choices=("random", "entropy", "low_confidence"),
        default="entropy"
    )
    parser.add_argument("--block_length", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.2)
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
