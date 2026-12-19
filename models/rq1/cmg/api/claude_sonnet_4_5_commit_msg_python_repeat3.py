import os
import json
import inspect
import time
from pathlib import Path

import anthropic


API_KEY = os.environ["API_KEY"]
BASE_URL = os.environ["API_ENDPOINT"]
MODEL = "claude-sonnet-4-5-20250929"
TEMPERATURE = 0.0
MAX_NEW_TOKENS = 256
EXPERIMENT_RUNS = 1
MAX_RETRIES = 6
TIMEOUT_SECONDS = 120.0
# Change to 1 for a one-sample API test; None runs the complete dataset.
LIMIT = None

PROJECT_ROOT = Path(os.environ["INPUT_DIR"]).resolve()
INPUT_FILE = PROJECT_ROOT /  "commitmsg_python_sample.jsonl"
OUTPUT_DIR = Path(os.environ["OUTPUT_DIR"])

EXAMPLE_DIFF = (
    "mmm a / tornado / locks . py <nl> ppp b / tornado / locks . py <nl> "
    "__all__ = [ ' Condition ' , ' Event ' , ' Semaphore ' ] <nl> "
    "- class _ContextManagerFuture ( Future ) : <nl> + class _ReleasingContextManager ( object ) : <nl> "
    "- def __init__ ( self , wrapped , exit_callback ) : <nl> + def __init__ ( self , obj ) : <nl> "
    "+ self . _obj = obj <nl> + def __enter__ ( self ) : pass <nl> "
    "+ def __exit__ ( self , exc_type , exc_val , exc_tb ) : <nl> + self . _obj . release ( ) <nl> "
    "def acquire ( self , timeout = None ) : <nl> - future = gen . _null_future <nl> + future = Future ( ) <nl> "
    "+ future . set_result ( _ReleasingContextManager ( self ) ) <nl> "
    "- return _ContextManagerFuture ( future , self . release ) <nl> + return future <nl>"
)
EXAMPLE_OUTPUT = "Simpler code for Semaphore . acquire ( ) as a context manager ."
SYSTEM_PROMPT = (
    "You are a programmer who made the TARGET CODE CHANGES. Write a one-line commit "
    "message for the TARGET CODE CHANGES. Do not describe changes from EXAMPLE CODE CHANGES."
)


def build_messages(diff):
    return [
        {"role": "user", "content": f"# EXAMPLE CODE CHANGES\n{EXAMPLE_DIFF}\n# Commit message:"},
        {"role": "assistant", "content": EXAMPLE_OUTPUT},
        {"role": "user", "content": f"# END EXAMPLE\n\n# TARGET CODE CHANGES\n{diff}\n# Commit message:"},
    ]


def load_samples():
    with INPUT_FILE.open("r", encoding="utf-8") as handle:
        samples = [json.loads(line) for line in handle if line.strip()]
    return samples if LIMIT is None else samples[:LIMIT]


def completed_ids(output_file):
    done = set()
    if not output_file.exists():
        return done
    with output_file.open("r", encoding="utf-8") as handle:
        for line in handle:
            try:
                record = json.loads(line)
                if record.get("sample_id") and not record.get("api_error"):
                    done.add(str(record["sample_id"]))
            except json.JSONDecodeError:
                continue
    return done


def response_text(message):
    return "".join(block.text for block in message.content if getattr(block, "type", None) == "text").strip()


def main():
    if API_KEY == "":
        raise ValueError("Set API_KEY first.")
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {INPUT_FILE}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    samples = load_samples()
    client = anthropic.Anthropic(
        base_url=BASE_URL, api_key=API_KEY, max_retries=MAX_RETRIES, timeout=TIMEOUT_SECONDS
    )

    create_parameters = inspect.signature(client.messages.create).parameters
    missing_parameters = {"temperature", "system"} - set(create_parameters)
    if missing_parameters:
        version = getattr(anthropic, "__version__", "unknown")
        # raise RuntimeError(
        #     f"Incompatible anthropic SDK ({version}); missing parameters: "
        #     f"{', '.join(sorted(missing_parameters))}. Upgrade it with: "
        #     "py -3 -m pip install --upgrade anthropic"
        # )

    for run_number in range(1, EXPERIMENT_RUNS + 1):
        output_file = OUTPUT_DIR / f"run_{run_number}.jsonl"
        done = completed_ids(output_file)
        print(f"\nRun {run_number}/{EXPERIMENT_RUNS}: {output_file}")
        with output_file.open("a", encoding="utf-8") as output:
            for index, sample in enumerate(samples, start=1):
                sid = str(sample.get("diff_id", f"idx_{index}"))
                if sid in done:
                    continue
                started = time.perf_counter()
                try:
                    message = client.messages.create(
                        model=MODEL,
                        max_tokens=MAX_NEW_TOKENS,
                        system=SYSTEM_PROMPT,
                        messages=build_messages(sample["perturbed_code"]),
                        extra_body={"temperature": TEMPERATURE},
                    )
                    elapsed = time.perf_counter() - started
                    usage = message.usage.model_dump()
                    record = dict(sample)
                    record.update({
                        "sample_id": sid, "experiment_run": run_number,
                        "generated_msg": response_text(message), "generation_time": elapsed,
                        "input_token_count": usage.get("input_tokens"),
                        "output_token_count": usage.get("output_tokens"), "api_usage": usage,
                        "api_request_id": getattr(message, "_request_id", None),
                        "stop_reason": message.stop_reason, "model": MODEL,
                        "temperature": TEMPERATURE, "max_new_tokens": MAX_NEW_TOKENS,
                    })
                    print(f"[{index}/{len(samples)}] input_tokens={usage.get('input_tokens')}, output_tokens={usage.get('output_tokens')}, time={elapsed:.2f}s")
                except Exception as exc:
                    record = dict(sample)
                    record.update({
                        "sample_id": sid, "experiment_run": run_number,
                        "api_error": f"{type(exc).__name__}: {exc}", "model": MODEL,
                        "temperature": TEMPERATURE, "max_new_tokens": MAX_NEW_TOKENS,
                    })
                    print(f"[{index}/{len(samples)}] ERROR: {record['api_error']}")
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
                output.flush()


if __name__ == "__main__":
    main()
