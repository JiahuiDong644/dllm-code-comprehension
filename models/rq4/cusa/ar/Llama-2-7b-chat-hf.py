import gc
import json
import os
import signal
import time
import traceback
from pathlib import Path

# Avoid libgomp warnings caused by an empty or otherwise invalid inherited value.
# This must be set before importing torch.
try:
    if int(os.environ.get("OMP_NUM_THREADS", "1")) <= 0:
        raise ValueError
except ValueError:
    os.environ["OMP_NUM_THREADS"] = "1"

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


# ==========================
# Config
# ==========================
MODEL_PATH = os.environ["MODEL_DIR"]
INPUT_DIR = Path(os.environ["INPUT_DIR"])
OUTPUT_DIR = Path(os.environ["OUTPUT_DIR"])
LOCAL_FILES_ONLY = True
MODEL_NAME = "Llama-2-7b-chat-hf"
GPU_ID = 0
# Greedy decoding is the safest default for length-extrapolation tests. Sampling
# can call torch.multinomial on NaN/Inf probabilities produced far beyond the
# model's trained context length and trigger an unrecoverable CUDA assertion.
TEMPERATURE = 0.0
TIMEOUT_SECONDS = 60000
# Hugging Face generate() requires a finite stopping criterion internally.
# This sentinel is effectively unreachable; normal generation stops only at EOS.
EFFECTIVELY_UNLIMITED_NEW_TOKENS = 2**31 - 1


def clear_cuda_memory():
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        except RuntimeError:
            pass


# ==========================
# Timeout Control (Linux only)
# ==========================
class TimeoutException(Exception):
    pass


def timeout_handler(signum, frame):
    raise TimeoutException("Generation timed out")


# ==========================
# Llama-2 Model Wrapper
# ==========================
class Llama2Generator:
    def __init__(self, gpu_id, temperature):
        self.temperature = temperature
        self.device = f"cuda:{gpu_id}"

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required, but no CUDA device is available.")
        torch.cuda.set_device(gpu_id)
        self.model_dtype = (
            torch.bfloat16
            if torch.cuda.is_bf16_supported()
            else torch.float16
        )

        # Allow TF32 for attention/matrix multiplications where PyTorch can use it.
        torch.backends.cuda.matmul.allow_tf32 = True

        print(f"Loading {MODEL_NAME} model on {self.device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_PATH,
            trust_remote_code=True,
            local_files_only=LOCAL_FILES_ONLY,
        )
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH,
            torch_dtype=self.model_dtype,
            attn_implementation="sdpa",
            trust_remote_code=True,
            local_files_only=LOCAL_FILES_ONLY,
        ).to(self.device).eval()
        print(
            f"Model loaded successfully on {self.device} | "
            f"dtype={self.model_dtype} | attention=sdpa.\n"
        )

    def generate(self, prompt_text: str):
        messages = [{"role": "user", "content": prompt_text}]

        # Do not impose a script-side input limit. The usable length is ultimately
        # determined by the model's context window and available GPU memory.
        inputs = self.tokenizer.apply_chat_template(
            messages,
            return_tensors="pt",
            return_dict=True,
            add_generation_prompt=True,
            truncation=False,
        )
        input_ids = inputs["input_ids"].to(self.device)
        attention_mask = inputs.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)
        input_token_count = input_ids.shape[1]

        if hasattr(signal, "SIGALRM"):
            signal.signal(signal.SIGALRM, timeout_handler)
            signal.alarm(TIMEOUT_SECONDS)

        cuda_context_corrupted = False
        try:
            generate_kwargs = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                # generate() requires a length criterion. This value is only an
                # implementation sentinel: EOS is the practical stopping rule.
                "max_new_tokens": EFFECTIVELY_UNLIMITED_NEW_TOKENS,
                "pad_token_id": self.tokenizer.pad_token_id,
                "eos_token_id": self.tokenizer.eos_token_id,
                "use_cache": True,
            }
            if self.temperature > 0:
                generate_kwargs.update(
                    do_sample=True,
                    temperature=self.temperature,
                    remove_invalid_values=True,
                )
            else:
                generate_kwargs["do_sample"] = False

            with torch.inference_mode():
                outputs = self.model.generate(**generate_kwargs)

            generated_token_ids = outputs[0, input_token_count:]
            output_token_count = generated_token_ids.numel()
            generation = self.tokenizer.decode(
                generated_token_ids.tolist(), skip_special_tokens=True
            ).strip()

            del outputs, generated_token_ids
            return generation, input_token_count, output_token_count

        except TimeoutException:
            print("Generation timed out.")
            return "GENERATION_TIMEOUT", input_token_count, 0
        except torch.cuda.OutOfMemoryError as exc:
            print(
                f"CUDA out of memory: input_tokens={input_token_count}, "
                f"generated_tokens=unknown: {exc}"
            )
            return "GENERATION_OOM", input_token_count, 0
        except RuntimeError as exc:
            error_text = str(exc).lower()
            if "device-side assert" in error_text:
                cuda_context_corrupted = True
                print(
                    "Fatal CUDA device-side assertion. The CUDA context cannot "
                    "be recovered; stopping this process."
                )
                traceback.print_exc()
                raise
            if "out of memory" in error_text:
                print(
                    f"CUDA out of memory: input_tokens={input_token_count}, "
                    f"generated_tokens=unknown: {exc}"
                )
                return "GENERATION_OOM", input_token_count, 0
            print(f"Generation error: {type(exc).__name__}: {exc}")
            traceback.print_exc()
            return "GENERATION_ERROR", input_token_count, 0
        except Exception as exc:
            if "device-side assert" in str(exc).lower():
                cuda_context_corrupted = True
                print(
                    "Fatal CUDA device-side assertion. The CUDA context cannot "
                    "be recovered; stopping this process."
                )
                traceback.print_exc()
                raise
            print(f"Generation error: {type(exc).__name__}: {exc}")
            traceback.print_exc()
            return "GENERATION_ERROR", input_token_count, 0
        finally:
            if hasattr(signal, "SIGALRM"):
                signal.alarm(0)
            del input_ids
            if attention_mask is not None:
                del attention_mask
            if not cuda_context_corrupted:
                clear_cuda_memory()


# ==========================
# Experiment Runner
# ==========================
def run_experiment(input_file, output_file, generator):
    input_file = Path(input_file)
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    if not input_file.exists():
        raise FileNotFoundError(f"Input file not found: {input_file}")

    with input_file.open("r", encoding="utf-8") as stream:
        data = json.load(stream)

    if isinstance(data, dict):
        samples = [data]
    elif isinstance(data, list):
        samples = data
    else:
        raise ValueError(f"Input must be a JSON object or array: {input_file}")

    processed_data = []
    processed_ids = set()
    if output_file.exists():
        try:
            with output_file.open("r", encoding="utf-8") as stream:
                existing_data = json.load(stream)
            if isinstance(existing_data, list):
                processed_data = existing_data
                processed_ids = {
                    item["id"] for item in existing_data if "id" in item
                }
            else:
                print("Existing output is not a JSON array; starting a new result.")
        except (OSError, json.JSONDecodeError) as exc:
            print(f"Could not load existing output; starting a new result: {exc}")

    total_samples = len(samples)
    print(f"\n{'=' * 60}")
    print(f"Model: {MODEL_NAME}")
    print(f"Processing file: {input_file.name}")
    print(f"Total samples: {total_samples}")
    print(f"Already processed: {len(processed_ids)}")
    print(f"{'=' * 60}\n")

    if len(processed_ids) >= total_samples:
        print(f"All samples in {input_file.name} are already processed.")
        return

    for idx, sample in enumerate(samples):
        sample_id = sample.get("id", f"idx_{idx}")
        if sample_id in processed_ids:
            continue

        prompt_text = sample.get("prompt", "")
        if not isinstance(prompt_text, str) or not prompt_text.strip():
            print(f"[{idx + 1}/{total_samples}] Empty prompt for id={sample_id}; skipping.")
            continue

        print(f"[{idx + 1}/{total_samples}] Processing id={sample_id} | stop=EOS")
        start_time = time.time()
        generated_msg, input_token_count, output_token_count = generator.generate(prompt_text)
        duration = time.time() - start_time

        result_sample = sample.copy()
        result_sample["generated_msg"] = generated_msg
        result_sample["generation_time"] = duration
        result_sample["input_token_count"] = input_token_count
        result_sample["output_token_count"] = output_token_count
        result_sample["generation_stopping_rule"] = "EOS"
        processed_data.append(result_sample)
        processed_ids.add(sample_id)

        # Save after every sample so an interrupted run can resume safely.
        with output_file.open("w", encoding="utf-8") as stream:
            json.dump(processed_data, stream, ensure_ascii=False, indent=2)

        preview = generated_msg[:100]
        suffix = "..." if len(generated_msg) > 100 else ""
        print(f"Done in {duration:.2f}s | Tokens: {input_token_count}->{output_token_count}")
        print(f"Generated: {preview}{suffix}\n")


# ==========================
# Entry
# ==========================
def main():
    input_dir = Path(INPUT_DIR)
    output_dir = Path(OUTPUT_DIR)

    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input directory not found: {input_dir}")

    input_files = sorted(input_dir.glob("*.json"))
    if not input_files:
        raise FileNotFoundError(f"No JSON files found in: {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print(f"Model: {MODEL_NAME}")
    print(f"Input directory = {input_dir}")
    print(f"Output directory= {output_dir}")
    print(f"JSON files      = {len(input_files)}")
    print(f"gpu_id          = {GPU_ID}")
    print(f"temperature     = {TEMPERATURE}")
    print("output length   = unlimited (stop at EOS)")
    print("=" * 60)

    # Only load one model. All JSON files are processed sequentially on GPU 0.
    generator = Llama2Generator(GPU_ID, TEMPERATURE)

    for file_index, input_file in enumerate(input_files, start=1):
        output_file = output_dir / input_file.name
        print(
            f"\n[{file_index}/{len(input_files)} files] "
            f"{input_file.name} -> {output_file}"
        )
        try:
            run_experiment(input_file, output_file, generator)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(
                f"Failed to process {input_file.name}: "
                f"{type(exc).__name__}: {exc}"
            )
            traceback.print_exc()

    print("\nAll JSON files have been processed.")


if __name__ == "__main__":
    main()
