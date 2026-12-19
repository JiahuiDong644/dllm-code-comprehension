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
MODEL_NAME = "DeepSeek-R1-Distill-Llama-8B"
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
# R1 Generator
# ==========================
class R1Generator:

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
        example_code = (
            "def mean(self, axis=None, keepdims=False):\n"
            "        return self._stat(axis, name='mean', keepdims=keepdims)"
        )
        example_docstring = "Return the mean of the array over the given axis."

        return (
            f"{example_code}\n"
            f"Code summary: {example_docstring}\n"
            f"\n"
            f"{diff}\n"
            f"You are a programmer who wrote the above code. "
            f"Please write a one-line summary comment for the above code.\n"
            f"Code summary:"
        )

    def generate(self, diff: str):
        prompt = self.build_prompt(diff)
        messages = [{"role": "user", "content": prompt}]

        model_inputs = self.tokenizer.apply_chat_template(
            messages,
            return_tensors="pt",
            return_dict=True,
            add_generation_prompt=True,
            truncation=True,
            max_length=INPUT_MAX_LENGTH
        ).to(self.device)

        # Recent Transformers versions return a BatchEncoding when
        # return_dict=True.  Passing that whole object as input_ids (and reading
        # .shape from it) raises AttributeError; extract the tensor explicitly.
        input_ids = model_inputs["input_ids"]
        attention_mask = model_inputs.get("attention_mask")
        input_token_count = input_ids.shape[1]

        signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(TIMEOUT_SECONDS)

        try:
            with torch.no_grad():
                gen_kwargs = dict(
                    input_ids=input_ids,
                    max_new_tokens=self.max_new_tokens,
                    pad_token_id=self.tokenizer.eos_token_id,
                    do_sample=self.temperature > 0,
                    **({"temperature": self.temperature, "top_p": TOP_P} if self.temperature > 0 else {})
                )
                if attention_mask is not None:
                    gen_kwargs["attention_mask"] = attention_mask
                output_ids = self.model.generate(**gen_kwargs)

            signal.alarm(0)

            new_ids = output_ids[0][input_ids.shape[1]:]
            output_token_count = new_ids.shape[0]
            raw_text = self.tokenizer.decode(new_ids, skip_special_tokens=True)

            # Some locally packaged DeepSeek tokenizers expose byte-level BPE
            # whitespace markers literally instead of converting them back.
            decoded_text = (raw_text
                            .replace("Ġ", " ")
                            .replace("Ċ", "\n")
                            .replace("ĉ", "\t")
                            .replace("▁", " "))

            # The DeepSeek chat template may prefill the opening <think> tag in
            # the prompt, so generated tokens can contain only </think>.
            if "</think>" in decoded_text:
                generation = decoded_text.rsplit("</think>", 1)[1]
            else:
                generation = re.sub(
                    r"<think>.*?</think>", "", decoded_text,
                    flags=re.DOTALL | re.IGNORECASE
                )

            # The requested result is a one-line code summary.
            generation = " ".join(generation.split()).strip()

            if not generation:
                generation = " ".join(decoded_text.split()).strip()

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
    generator = R1Generator(gpu_id, max_new_tokens, temperature)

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
    parser.add_argument("--max_new_tokens", type=int, default=1024,
                        help="Larger default to accommodate <think> reasoning chain")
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
