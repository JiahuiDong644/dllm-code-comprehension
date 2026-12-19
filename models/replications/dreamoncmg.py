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
