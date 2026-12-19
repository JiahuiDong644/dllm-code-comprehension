import json
import torch
import signal
import time
import argparse
from pathlib import Path
from transformers import AutoModel, AutoTokenizer

import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import numpy as np
import torch.nn.functional as F


def add_gumbel_noise(logits, temperature):
    if temperature == 0:
        return logits
    noise = torch.zeros_like(logits).uniform_().clamp_(1e-20, 1)
    gumbel = noise.log_().neg_().log_().neg_()
    gumbel.mul_(temperature)
    return logits + gumbel


def get_num_transfer_tokens(mask_index, steps):
    mask_num = mask_index.sum(dim=1, keepdim=True)
    base = mask_num // steps
    remainder = mask_num % steps
    num_transfer_tokens = torch.zeros(mask_num.size(0), steps, device=mask_index.device, dtype=torch.int64) + base
    for i in range(mask_num.size(0)):
        num_transfer_tokens[i, :remainder[i]] += 1
    return num_transfer_tokens


@torch.no_grad()
def llada_generate(model, prompt, attention_mask=None, steps=128, gen_length=128,
                   block_length=128, temperature=0., remasking='entropy', mask_id=126336):
    # 【改动1】原来用硬编码的 model.device（依赖模型内部属性）
    # 现在显式从 prompt 张量获取设备，和模型加载的设备保持一致
    # 这样不依赖模型内部实现，更稳健
    device = prompt.device

    x = torch.full((prompt.shape[0], prompt.shape[1] + gen_length), mask_id, dtype=torch.long).to(device)
    x[:, :prompt.shape[1]] = prompt.clone()

    if attention_mask is not None:
        attention_mask = torch.cat([
            attention_mask,
            # 【改动2】原来是 device=model.device，改为 device=device
            torch.ones((prompt.shape[0], gen_length), dtype=attention_mask.dtype, device=device)
        ], dim=-1)

    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length
    assert steps % num_blocks == 0
    steps = steps // num_blocks

    for num_block in range(num_blocks):
        block_mask_index = (x[:, prompt.shape[1] + num_block * block_length:
                               prompt.shape[1] + (num_block + 1) * block_length] == mask_id)
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps)

        for i in range(steps):
            mask_index = (x == mask_id)
            logits = model(x, attention_mask=attention_mask).logits
            logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
            x0 = torch.argmax(logits_with_noise, dim=-1)
            del logits_with_noise

            if remasking == 'low_confidence':
                p = F.softmax(logits, dim=-1)
                x0_p = torch.squeeze(torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1)
                del p
            elif remasking == 'random':
                x0_p = torch.rand((x0.shape[0], x0.shape[1]), device=x0.device)
            elif remasking == 'entropy':
                p = F.softmax(logits.float(), dim=-1)
                entropy = -torch.sum(p * torch.log(p + 1e-10), dim=-1)
                x0_p = -entropy
                del p, entropy
            else:
                raise NotImplementedError(remasking)

            del logits

            x0_p[:, prompt.shape[1] + (num_block + 1) * block_length:] = -np.inf
            x0 = torch.where(mask_index, x0, x)
            confidence = torch.where(mask_index, x0_p, -np.inf)

            transfer_index = torch.zeros_like(x0, dtype=torch.bool, device=x0.device)
            for j in range(confidence.shape[0]):
                _, select_index = torch.topk(confidence[j], k=num_transfer_tokens[j, i])
                transfer_index[j, select_index] = True
            x[transfer_index] = x0[transfer_index]

    return x


# ==========================
# Config
# ==========================
MODEL_PATH = os.environ["MODEL_DIR"]
# 【改动3】删除全局 DEVICE = "cuda"，改由命令行参数 --gpu_id 传入
LOCAL_FILES_ONLY = True
MODEL_NAME = "LLaDA-8B-Instruct"
INPUT_MAX_LENGTH = 4096
TIMEOUT_SECONDS = 600


# ==========================
# Timeout Control
# ==========================
class TimeoutException(Exception):
    pass

def timeout_handler(signum, frame):
    raise TimeoutException("Generation timed out")


# ==========================
# LLaDA-8B-Instruct Model Wrapper
# ==========================
class LLaDAGenerator:

    # 【改动4】__init__ 新增 gpu_id 参数（放在第一位）
    def __init__(self, gpu_id, max_new_tokens, diffusion_steps, remask_strategy, block_length, temperature):
        self.max_new_tokens = max_new_tokens
        self.diffusion_steps = diffusion_steps
        self.remask_strategy = remask_strategy
        self.block_length = block_length
        self.temperature = temperature

        # 【改动5】用 gpu_id 构造具体设备字符串，如 "cuda:0" / "cuda:1"
        self.device = f"cuda:{gpu_id}"

        # 【改动6】显式设置当前进程的默认 CUDA 设备，防止内部操作偷用 GPU 0
        torch.cuda.set_device(gpu_id)

        print(f"Loading LLaDA-8B-Instruct model on {self.device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_PATH, trust_remote_code=True, local_files_only=LOCAL_FILES_ONLY
        )
        self.tokenizer.padding_side = 'left'

        self.model = AutoModel.from_pretrained(
            MODEL_PATH, torch_dtype=torch.bfloat16,
            trust_remote_code=True, local_files_only=LOCAL_FILES_ONLY
        # 【改动7】.to(DEVICE) → .to(self.device)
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
        messages = [{"role": "user", "content": prompt}]

        inputs = self.tokenizer.apply_chat_template(
            messages, return_tensors="pt", return_dict=True,
            add_generation_prompt=True, truncation=True, max_length=INPUT_MAX_LENGTH
        )

        # 【改动8】.to(DEVICE) → .to(self.device)
        input_ids = inputs.input_ids.to(self.device)
        attention_mask = inputs.attention_mask.to(self.device)
        input_token_count = input_ids.shape[1]

        signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(TIMEOUT_SECONDS)

        try:
            with torch.no_grad():
                out = llada_generate(
                    self.model, input_ids,
                    attention_mask=attention_mask,
                    steps=self.diffusion_steps,
                    gen_length=self.max_new_tokens,
                    block_length=self.block_length,
                    temperature=self.temperature,
                    remasking=self.remask_strategy,
                )

            signal.alarm(0)
            generated_token_ids = out[0][input_ids.shape[1]:]
            output_token_count = len(generated_token_ids)
            generation = self.tokenizer.decode(
                generated_token_ids.tolist(), skip_special_tokens=True
            ).strip()
            return generation, input_token_count, output_token_count

        except TimeoutException:
            print("Generation timed out.")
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
# 【改动9】新增 gpu_id 参数并透传给 LLaDAGenerator
def run_experiment(input_path, output_path, gpu_id, max_new_tokens, diffusion_steps,
                   remask_strategy, block_length, temperature):

    # 【改动10】构造 generator 时传入 gpu_id
    generator = LLaDAGenerator(gpu_id, max_new_tokens, diffusion_steps, remask_strategy, block_length, temperature)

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
    # 【改动11】新增 --gpu_id 参数，默认 0
    parser.add_argument("--gpu_id", type=int, default=0,
                        help="Which GPU to use (0-3). Default: 0")
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--diffusion_steps", type=int, default=128)
    parser.add_argument("--remask_strategy", type=str, default="entropy")
    parser.add_argument("--block_length", type=int, default=1)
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
        gpu_id=args.gpu_id,             # 【改动12】透传给 run_experiment
        max_new_tokens=args.max_new_tokens,
        diffusion_steps=args.diffusion_steps,
        remask_strategy=args.remask_strategy,
        block_length=args.block_length,
        temperature=args.temperature,
    )
