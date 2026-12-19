import gc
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

def clear_cuda_memory():
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        except Exception:
            pass
    gc.collect()


def add_gumbel_noise(logits, temperature):
    if temperature == 0:
        return logits
    # 不升 float64，直接在 bfloat16/float32 上操作
    # 用标准 Gumbel 采样：g = -log(-log(U))，数学上等价
    noise = torch.zeros_like(logits).uniform_().clamp_(1e-20, 1)
    gumbel = noise.log_().neg_().log_().neg_()  # 全部 in-place，只用一个额外张量
    gumbel.mul_(temperature)                     # in-place 乘以 temperature
    return logits + gumbel                       # 加法等价于原来的除法形式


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
    device = prompt.device

    x = torch.full((prompt.shape[0], prompt.shape[1] + gen_length), mask_id, dtype=torch.long).to(device)
    x[:, :prompt.shape[1]] = prompt.clone()

    if attention_mask is not None:
        attention_mask = torch.cat([
            attention_mask,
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
            elif remasking == 'random':
                x0_p = torch.rand((x0.shape[0], x0.shape[1]), device=x0.device)
            elif remasking == 'entropy':
                # 原代码：p = F.softmax(logits.to(torch.float64), dim=-1)
                # 改为：用 float32 足够，entropy 不需要 float64 精度
                p = F.softmax(logits.float(), dim=-1)   # float32 即可
                entropy = -torch.sum(p * torch.log(p + 1e-10), dim=-1)
                x0_p = -entropy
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
LOCAL_FILES_ONLY = True
MODEL_NAME = "LLaDA-1.5"
TIMEOUT_SECONDS = 60000


# ==========================
# Timeout Control
# ==========================
class TimeoutException(Exception):
    pass

def timeout_handler(signum, frame):
    raise TimeoutException("Generation timed out")


# ==========================
# LLaDA-1.5 Model Wrapper
# ==========================
class LLaDA15Generator:

    def __init__(self, model_path, gpu_id, max_new_tokens, diffusion_steps, remask_strategy, block_length, temperature):
        self.model_path = model_path
        self.max_new_tokens = max_new_tokens if max_new_tokens > 0 else 128
        self.diffusion_steps = diffusion_steps
        self.remask_strategy = remask_strategy
        self.block_length = block_length
        self.temperature = temperature

        self.device = f"cuda:{gpu_id}"
        torch.cuda.set_device(gpu_id)

        print(f"Loading {MODEL_NAME} model from {self.model_path} on {self.device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path, trust_remote_code=True, local_files_only=LOCAL_FILES_ONLY
        )
        self.tokenizer.padding_side = 'left'

        self.model = AutoModel.from_pretrained(
            self.model_path, torch_dtype=torch.bfloat16,
            trust_remote_code=True, local_files_only=LOCAL_FILES_ONLY
        ).to(self.device).eval()
        print(f"Model loaded successfully on {self.device}.\n")

    def generate(self, prompt_text: str, max_new_tokens=None):
        messages = [{"role": "user", "content": prompt_text}]

        inputs = self.tokenizer.apply_chat_template(
            messages, return_tensors="pt", return_dict=True,
            add_generation_prompt=True, truncation=False
        )

        input_ids = inputs.input_ids.to(self.device)
        attention_mask = inputs.attention_mask.to(self.device)
        input_token_count = input_ids.shape[1]

        signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(TIMEOUT_SECONDS)

        try:
            effective_max_new_tokens = self.max_new_tokens
            if max_new_tokens is not None and max_new_tokens > 0:
                effective_max_new_tokens = max_new_tokens

            with torch.no_grad():
                out = llada_generate(
                    self.model, input_ids,
                    attention_mask=attention_mask,
                    steps=self.diffusion_steps,
                    gen_length=effective_max_new_tokens,
                    block_length=self.block_length,
                    temperature=self.temperature,
                    remasking=self.remask_strategy,
                )

            generated_token_ids = out[0][input_ids.shape[1]:]
            output_token_count = len(generated_token_ids)
            generation = self.tokenizer.decode(
                generated_token_ids.tolist(), skip_special_tokens=True
            ).strip()

            del out
            del generated_token_ids
            del input_ids
            del attention_mask
            clear_cuda_memory()
            return generation, input_token_count, output_token_count

        except TimeoutException:
            print("⚠️ Generation timed out.")
            clear_cuda_memory()
            return "GENERATION_TIMEOUT", input_token_count, 0
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print(f"❌ CUDA Out of Memory! Input length: {input_token_count}")
                clear_cuda_memory()
                return "GENERATION_OOM", input_token_count, 0
            else:
                print("⚠️ Generation error:", e)
                clear_cuda_memory()
                return "GENERATION_ERROR", input_token_count, 0
        except Exception as e:
            import traceback
            traceback.print_exc()
            clear_cuda_memory()
            return "GENERATION_ERROR", input_token_count, 0
        finally:
            signal.alarm(0)


# ==========================
# Experiment Runner
# ==========================
def run_experiment(input_file, output_file, model_path, gpu_id, max_new_tokens, diffusion_steps,
                   remask_strategy, block_length, temperature):

    input_file = Path(input_file)
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    if not input_file.exists():
        print(f"⚠️ Input file not found: {input_file}")
        return

    with open(input_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        samples = [data]
    elif isinstance(data, list):
        samples = data
    else:
        print(f"⚠️ Invalid format in {input_file}")
        return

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

    generator = LLaDA15Generator(
        model_path, gpu_id, max_new_tokens, diffusion_steps,
        remask_strategy, block_length, temperature
    )

    for idx, sample in enumerate(samples):
        sample_id = sample.get("id", f"idx_{idx}")
        if sample_id in processed_ids:
            continue

        prompt_text = sample.get("prompt", "")
        if not prompt_text.strip():
            print(f"[{idx+1}/{total_samples}] ⚠️ Empty prompt for id={sample_id}, skipping.")
            clear_cuda_memory()
            continue

        ans_length_value = sample.get("ans_length")
        try:
            effective_max_new_tokens = int(ans_length_value)
            if effective_max_new_tokens <= 0:
                raise ValueError
        except (TypeError, ValueError):
            effective_max_new_tokens = max_new_tokens
            print(
                f"[{idx+1}/{total_samples}] Warning: invalid ans_length for "
                f"id={sample_id}; falling back to {max_new_tokens}."
            )

        print(f"[{idx+1}/{total_samples}] Processing id={sample_id} | max_new_tokens={effective_max_new_tokens}")

        start_time = time.time()
        generated_msg, input_token_count, output_token_count = generator.generate(
            prompt_text,
            max_new_tokens=effective_max_new_tokens,
        )
        duration = time.time() - start_time

        result_sample = sample.copy()
        result_sample["generated_msg"] = generated_msg
        result_sample["generation_time"] = duration
        result_sample["input_token_count"] = input_token_count
        result_sample["output_token_count"] = output_token_count
        result_sample["max_new_tokens_used"] = effective_max_new_tokens

        processed_data.append(result_sample)
        processed_ids.add(sample_id)

        with open(output_file, "w", encoding="utf-8") as fout:
            json.dump(processed_data, fout, ensure_ascii=False, indent=2)

        print(f"→ Done in {duration:.2f}s | Tokens: {input_token_count}->{output_token_count}")
        print(f"→ Generated: {generated_msg[:100]}{'...' if len(generated_msg) > 100 else ''}\n")

        clear_cuda_memory()


# ==========================
# Entry
# ==========================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", "--input_path", dest="input_path", required=True)
    parser.add_argument("--output_file", "--output_path", dest="output_path", required=True)
    parser.add_argument("--model_path", type=str, default=MODEL_PATH,
                        help=f"Local LLaDA-1.5 model path. Default: {MODEL_PATH}")
    parser.add_argument("--gpu_id", type=int, default=0,
                        help="Which GPU to use (0-3). Default: 0")
    parser.add_argument("--max_new_tokens", type=int, default=0)
    parser.add_argument("--diffusion_steps", type=int, default=128)
    parser.add_argument("--remask_strategy", type=str, default="entropy")
    parser.add_argument("--block_length", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()

    print("=" * 50)
    print(f"Model: {MODEL_NAME}")
    print(f"model_path       = {args.model_path}")
    print(f"gpu_id           = {args.gpu_id}")
    print(f"max_new_tokens   = {args.max_new_tokens}")
    print(f"diffusion_steps  = {args.diffusion_steps}")
    print(f"remask_strategy  = {args.remask_strategy}")
    print(f"block_length     = {args.block_length}")
    print(f"temperature      = {args.temperature}")
    print("=" * 50)

    run_experiment(
        input_file=args.input_path,
        output_file=args.output_path,
        model_path=args.model_path,
        gpu_id=args.gpu_id,
        max_new_tokens=args.max_new_tokens,
        diffusion_steps=args.diffusion_steps,
        remask_strategy=args.remask_strategy,
        block_length=args.block_length,
        temperature=args.temperature,
    )
