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
# 【改动1】删除了全局 DEVICE = "cuda"，改由命令行参数 --gpu_id 传入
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

    # 【改动2】__init__ 新增 gpu_id 参数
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

        print(f"Loading DiffuCoder-7B-cpGRPO model on {self.device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_PATH, trust_remote_code=True, local_files_only=LOCAL_FILES_ONLY
        )
        self.model = AutoModel.from_pretrained(
            MODEL_PATH, torch_dtype=torch.bfloat16,
            trust_remote_code=True, local_files_only=LOCAL_FILES_ONLY
        # 【改动5】.to(DEVICE) → .to(self.device)
        ).to(self.device).eval()
        print(f"Model loaded successfully on {self.device}.\n")


    def generate(self, diff: str):
        example_code = (
            "def mean(self, axis=None, keepdims=False):\n"
            "        return self._stat(axis, name='mean', keepdims=keepdims)"
        )
        example_docstring = "Return the mean of the array over the given axis."

        prompt = (
            f"{example_code}\n"
            f"Code summary: {example_docstring}\n"
            f"\n"
            f"{diff}\n"
            f"You are a programmer who wrote the above code. "
            f"Please write a one-line summary comment for the above code.\n"
            f"Code summary:"
        )

        inputs = self.tokenizer(
            prompt, return_tensors="pt", truncation=True,
            max_length=INPUT_MAX_LENGTH, return_attention_mask=True
        )

        # 【改动6】.to(DEVICE) → .to(self.device)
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
            import traceback
            traceback.print_exc()
            print("⚠️ Generation error:", e)
            return "GENERATION_ERROR", input_token_count, 0
        finally:
            signal.alarm(0)
