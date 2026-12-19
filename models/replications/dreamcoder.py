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
# 【改动1】删除全局 DEVICE = "cuda"，改由命令行参数 --gpu_id 传入
LOCAL_FILES_ONLY = True
MODEL_NAME = "Dream-Coder-v0-Instruct-7B"
INPUT_MAX_LENGTH = 4096
TIMEOUT_SECONDS = 600
TOP_P = 0.95


def _map_remask_strategy(strategy):
    if strategy == "random":
        return "origin"
    elif strategy in ("entropy"):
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
# Dream-Coder Model Wrapper
# ==========================
class DreamCoderGenerator:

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

        print(f"Loading Dream-Coder-v0-Instruct-7B model on {self.device}...")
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
        messages = [{"role": "user", "content": prompt}]

        inputs = self.tokenizer.apply_chat_template(
            messages, return_tensors="pt", return_dict=True,
            add_generation_prompt=True, truncation=True, max_length=INPUT_MAX_LENGTH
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
                    # 【改动7】删除 block_size 参数
                    # Dream 系列官方文档里没有 block_size，和 Dream-v0-Instruct-7B 一致
                    alg=_map_remask_strategy(self.remask_strategy),
                )

            signal.alarm(0)
            generated_token_ids = output.sequences[0][len(input_ids[0]):]
            output_token_count = len(generated_token_ids)
            generation = self.tokenizer.decode(generated_token_ids.tolist())
            if self.tokenizer.eos_token and self.tokenizer.eos_token in generation:
                generation = generation.split(self.tokenizer.eos_token)[0]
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
