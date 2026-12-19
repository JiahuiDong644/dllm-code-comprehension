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
# 【改动1】删除了全局 DEVICE = "cuda"
# 原来是 DEVICE = "cuda"，固定用默认GPU（通常是GPU 0）
# 现在改成由命令行参数 --gpu_id 传入，在 DiffuCoderGenerator 里动态构造
LOCAL_FILES_ONLY = True
MODEL_NAME = "DiffuCoder-7B-cpGRPO"
INPUT_MAX_LENGTH = 4096
TIMEOUT_SECONDS = 600
TOP_P = 0.95


def _map_remask_strategy(strategy):
    if strategy == "random":
        return "origin"
    elif strategy in ("low_confidence"):
        return "low_confidence"
    elif strategy in ("entropy"):
        return "entropy"
    else:
        raise ValueError("remask_strategy must be 'random' 'entropy' or 'low_confidence'")


# ==========================
# Timeout Control
# ==========================
class TimeoutException(Exception):
    pass

def timeout_handler(signum, frame):
    raise TimeoutException("Generation timed out")


# ==========================
# DiffuCoder Generator
# ==========================
class DiffuCoderGenerator:

    # 【改动2】__init__ 新增 gpu_id 参数（整数，比如 0 / 1 / 2 / 3）
    # 原来签名是 def __init__(self, max_new_tokens, diffusion_steps, remask_strategy, block_length, temperature)
    # 现在改为    def __init__(self, gpu_id, max_new_tokens, ...)
    def __init__(self, gpu_id, max_new_tokens, diffusion_steps, remask_strategy, block_length, temperature):
        self.max_new_tokens = max_new_tokens
        self.diffusion_steps = diffusion_steps
        self.remask_strategy = remask_strategy
        self.block_length = block_length
        self.temperature = temperature

        # 【改动3】用 gpu_id 构造具体的设备字符串，比如 "cuda:0" / "cuda:1"
        # 原来是用全局变量 DEVICE = "cuda"，所有进程都抢 GPU 0
        # 现在每个进程传不同的 gpu_id，就会用不同的卡
        self.device = f"cuda:{gpu_id}"

        # 【改动4】显式设置当前进程的默认 CUDA 设备
        # 这一行很重要：有些 transformers 内部操作会用"默认设备"而不是你指定的设备
        # set_device 确保整个进程内所有 CUDA 操作都默认落在这张卡上
        torch.cuda.set_device(gpu_id)

        print(f"Loading DiffuCoder-7B-cpGRPO model on {self.device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_PATH, trust_remote_code=True, local_files_only=LOCAL_FILES_ONLY
        )
        self.model = AutoModel.from_pretrained(
            MODEL_PATH, torch_dtype=torch.bfloat16,
            trust_remote_code=True, local_files_only=LOCAL_FILES_ONLY
        # 【改动5】.to(DEVICE) → .to(self.device)
        # 原来 .to(DEVICE) 用全局变量，固定是 "cuda"（即 GPU 0）
        # 现在 .to(self.device) 用实例变量，是 "cuda:0" / "cuda:1" 等
        ).to(self.device).eval()
        print(f"Model loaded successfully on {self.device}.\n")


    def generate(self, diff: str):
        example_diff = (
            "mmm a / library / src / main / java / com / bumptech / glide / RequestBuilder . java <nl> "
            "ppp b / library / src / main / java / com / bumptech / glide / RequestBuilder . java <nl> "
            "private Request buildRequestRecursive ( Target < TranscodeType > target , <nl> "
            "thumbPriority , <nl> "
            "thumbOverrideWidth , <nl> "
            "thumbOverrideHeight , <nl> "
            "- requestOptions ) ; <nl> "
            "+ thumbnailBuilder . requestOptions ) ; <nl> "
            "isThumbnailBuilt = false ; <nl> "
            "coordinator . setRequests ( fullRequest , thumbRequest ) ; <nl> "
            "return coordinator ; <nl>"
        )
        example_msg = "Use the thumb builder ' s RequestOptions when building the thumb request ."

        prompt = (
            f"{example_diff}\n"
            f"Commit message: {example_msg}\n"
            f"\n"
            f"{diff}\n"
            f"You are a programmer who makes the above code changes. "
            f"Please write a one-line commit message for the above code change.\n"
            f"Commit message:"
        )

        inputs = self.tokenizer(
            prompt, return_tensors="pt", truncation=True,
            max_length=INPUT_MAX_LENGTH, return_attention_mask=True
        )

        # 【改动6】input_ids.to(DEVICE) → .to(self.device)，attention_mask 同理
        # 原因同改动5：张量必须和模型在同一张卡上，否则会报设备不匹配的错误
        input_ids = inputs.input_ids.to(self.device)
        attention_mask = inputs.attention_mask.to(self.device)
        input_token_count = input_ids.shape[1]

        signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(TIMEOUT_SECONDS)

        try:
            with torch.no_grad():
                output = self.model.diffusion_generate(
                    input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=self.max_new_tokens,
                    output_history=False,
                    return_dict_in_generate=True,
                    steps=self.diffusion_steps,
                    temperature=self.temperature,
                    top_p=TOP_P,
                    block_size=self.block_length,
                    alg=_map_remask_strategy(self.remask_strategy),
                )

            signal.alarm(0)
            generated_token_ids = output.sequences[0][len(input_ids[0]):]
            output_token_count = len(generated_token_ids)
            generation = self.tokenizer.decode(generated_token_ids.tolist())

            if self.tokenizer.eos_token and self.tokenizer.eos_token in generation:
                generation = generation.split(self.tokenizer.eos_token)[0]
            for stop_token in ["<|im_end|>", "<|dlm_pad|>"]:
                if stop_token in generation:
                    generation = generation.split(stop_token)[0]

            return generation.strip(), input_token_count, output_token_count

        except TimeoutException:
            print("⚠️ Generation timed out.")
            return "GENERATION_TIMEOUT", input_token_count, 0
        except Exception as e:
            print("⚠️ Generation error:", e)
            return "GENERATION_ERROR", input_token_count, 0
        finally:
            signal.alarm(0)


# ==========================
# Experiment Runner
# ==========================
# 【改动7】run_experiment 新增 gpu_id 参数，并透传给 DiffuCoderGenerator
# 原来没有 gpu_id，现在加在第三个位置
def run_experiment(input_path, output_path, gpu_id, max_new_tokens, diffusion_steps,
                   remask_strategy, block_length, temperature):

    # 【改动8】构造 generator 时传入 gpu_id
    # 原来是 DiffuCoderGenerator(max_new_tokens, ...)
    # 现在是 DiffuCoderGenerator(gpu_id, max_new_tokens, ...)
    generator = DiffuCoderGenerator(gpu_id, max_new_tokens, diffusion_steps, remask_strategy, block_length, temperature)

    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    experiment_config = {
        "model": MODEL_NAME,
        "gpu_id": gpu_id,           # 顺便把 gpu_id 也记录到输出文件里，方便事后排查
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
    # 【改动9】新增 --gpu_id 参数
    # 默认值为 0，即不传参时用 GPU 0
    # 启动4个进程时分别传 --gpu_id 0 / 1 / 2 / 3 即可让每个进程用不同的卡
    parser.add_argument("--gpu_id", type=int, default=0,
                        help="Which GPU to use (0-3). Default: 0")
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--diffusion_steps", type=int, default=128)
    parser.add_argument("--remask_strategy", type=str, default="low_confidence")
    parser.add_argument("--block_length", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()

    print("=" * 50)
    print(f"Model: {MODEL_NAME}")
    print(f"gpu_id           = {args.gpu_id}")   # 打印出来方便确认用了哪张卡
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
