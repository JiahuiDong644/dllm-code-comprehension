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
LOCAL_FILES_ONLY = True
MODEL_NAME = "CodeLlama-7B-Instruct-hf"
TOP_P = 0.95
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
# CodeLlama Generator
# ==========================
class CodeLlamaGenerator:

    def __init__(self, gpu_id, max_new_tokens, temperature):
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.device = f"cuda:{gpu_id}"
        torch.cuda.set_device(gpu_id)

        print(f"Loading {MODEL_NAME} model on {self.device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_PATH,
            trust_remote_code=True,
            local_files_only=LOCAL_FILES_ONLY
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH,
            torch_dtype=torch.float16,
            trust_remote_code=True,
            local_files_only=LOCAL_FILES_ONLY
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

        return (
            f"{example_diff}\n"
            f"Commit message: {example_msg}\n"
            f"\n"
            f"{diff}\n"
            f"You are a programmer who makes the above code changes. "
            f"Please write a one-line commit message for the above code change.\n"
            f"Commit message:"
        )

    def generate(self, diff: str):
        prompt = self.build_prompt(diff)

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=INPUT_MAX_LENGTH
        )

        input_ids = inputs["input_ids"].to(self.device)
        attention_mask = inputs["attention_mask"].to(self.device)
        input_token_count = input_ids.size(1)

        signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(TIMEOUT_SECONDS)

        try:
            with torch.no_grad():
                generate_kwargs = {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "max_new_tokens": self.max_new_tokens,
                    "pad_token_id": self.tokenizer.eos_token_id
                }
                if self.temperature > 0:
                    generate_kwargs.update({
                        "do_sample": True,
                        "temperature": self.temperature,
                        "top_p": TOP_P
                    })
                else:
                    generate_kwargs["do_sample"] = False

                outputs = self.model.generate(**generate_kwargs)

            signal.alarm(0)

            generated_token_ids = outputs[0][input_ids.size(1):]
            output_token_count = generated_token_ids.size(0)
            generation = self.tokenizer.decode(generated_token_ids, skip_special_tokens=True).strip()
            return generation, input_token_count, output_token_count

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
