import os
import json
import torch
import signal
import time
import argparse
import re
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer

# ==========================
# Config
# ==========================
MODEL_PATH = os.environ["MODEL_DIR"]
LOCAL_FILES_ONLY = True
MODEL_NAME = "Qwen3-8B"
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
# Qwen3 Generator
# ==========================
class QwenGenerator:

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
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH,
            torch_dtype=torch.float16,
            trust_remote_code=True,
            local_files_only=LOCAL_FILES_ONLY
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
        messages = [{"role": "user", "content": prompt}]

        inputs = self.tokenizer.apply_chat_template(
            messages,
            return_tensors="pt",
            add_generation_prompt=True,
            truncation=True,
            max_length=INPUT_MAX_LENGTH
        )

        if isinstance(inputs, torch.Tensor):
            input_ids = inputs
            attention_mask = None
        else:
            input_ids = inputs["input_ids"]
            attention_mask = inputs.get("attention_mask", None)

        input_ids = input_ids.to(self.device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)

        input_token_count = input_ids.size(1)

        signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(TIMEOUT_SECONDS)

        try:
            with torch.no_grad():
                generate_kwargs = {
                    "input_ids": input_ids,
                    "max_new_tokens": self.max_new_tokens,
                    "pad_token_id": self.tokenizer.eos_token_id
                }
                if attention_mask is not None:
                    generate_kwargs["attention_mask"] = attention_mask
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

            generation = self.tokenizer.decode(generated_token_ids, skip_special_tokens=True)
            original_generation = generation

            if "<think>" in generation:
                generation = re.sub(r"<think>.*?</think>", "", generation, flags=re.DOTALL)
            generation = re.sub(r"<analysis>.*?</analysis>", "", generation, flags=re.DOTALL)
            generation = re.sub(r"<reasoning>.*?</reasoning>", "", generation, flags=re.DOTALL)
            generation = generation.strip()

            if "\n\n" in generation:
                parts = [p.strip() for p in generation.split("\n\n") if p.strip()]
                if parts:
                    generation = parts[-1]

            if not generation:
                generation = original_generation

            return generation, input_token_count, output_token_count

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
def run_experiment(input_path, output_path, gpu_id, max_new_tokens, temperature):
    generator = QwenGenerator(gpu_id, max_new_tokens, temperature)

    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    experiment_config = {
        "model": MODEL_NAME,
        "gpu_id": gpu_id,
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
        "top_p": TOP_P,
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
    parser.add_argument("--gpu_id", type=int, default=0,
                        help="Which GPU to use (0-3). Default: 0")
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()

    print("=" * 50)
    print(f"Model: {MODEL_NAME}")
    print(f"gpu_id         = {args.gpu_id}")
    print(f"max_new_tokens = {args.max_new_tokens}")
    print(f"temperature    = {args.temperature}")
    print("=" * 50)

    run_experiment(
        input_path=args.input_path,
        output_path=args.output_path,
        gpu_id=args.gpu_id,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
    )
