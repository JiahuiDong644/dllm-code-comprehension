"""Self-contained Mercury 2 / commit message / Python experiment."""

import os
import json
import random
import time
from pathlib import Path
import requests

API_KEY = os.environ["API_KEY"]
API_URL = os.environ["API_ENDPOINT"]
MODEL = "mercury-2"
TEMPERATURE_LIST = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
MAX_NEW_TOKENS_LIST = (64, 128, 512, 1024)
DEFAULT_TEMPERATURE = 0.75
DEFAULT_MAX_NEW_TOKENS = 256

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(os.environ["INPUT_DIR"]).resolve()
INPUT_PATH = PROJECT_ROOT /  "commitmsg_python_sample.jsonl"
OUTPUT_DIR = Path(os.environ["OUTPUT_DIR"])
INPUT_FIELD = "perturbed_code"
TIMEOUT_SECONDS = 180
MAX_RETRIES = 6
LIMIT = None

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
EXAMPLE_MESSAGE = "Simpler code for Semaphore . acquire ( ) as a context manager ."


def build_prompt(diff):
    return [
        {"role": "system", "content": (
            "# TASK\n# You are a programmer who made the TARGET CODE CHANGES below. "
            "Write a one-line commit message for the TARGET CODE CHANGES.\n"
            "# Do not describe changes from EXAMPLE CODE CHANGES.")},
        {"role": "user", "content": f"# EXAMPLE CODE CHANGES\n{EXAMPLE_DIFF}\n# Commit message:"},
        {"role": "assistant", "content": EXAMPLE_MESSAGE},
        {"role": "user", "content": f"# END EXAMPLE\n\n# TARGET CODE CHANGES\n{diff}\n# Commit message:"},
    ]


def wait_before_retry(attempt, retry_after):
    try:
        delay = float(retry_after) if retry_after else min(60.0, 2**attempt)
    except ValueError:
        delay = min(60.0, 2**attempt)
    time.sleep(delay + random.uniform(0, 0.5))


def request_completion(session, messages, temperature, max_new_tokens):
    payload = {"model": MODEL, "messages": messages, "temperature": temperature,
               "max_tokens": max_new_tokens, "reasoning_effort": "instant", "stream": False}
    headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
    for attempt in range(MAX_RETRIES + 1):
        try:
            response = session.post(API_URL, headers=headers, json=payload, timeout=TIMEOUT_SECONDS)
        except requests.RequestException as exc:
            if attempt == MAX_RETRIES:
                raise RuntimeError(f"Network request failed: {exc}") from exc
            wait_before_retry(attempt, None)
            continue
        if (response.status_code == 429 or response.status_code >= 500) and attempt < MAX_RETRIES:
            wait_before_retry(attempt, response.headers.get("Retry-After"))
            continue
        if not response.ok:
            raise RuntimeError(f"API HTTP {response.status_code}: {response.text[:1000]}")
        data = response.json()
        try:
            text = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"Unexpected API response: {json.dumps(data)[:1000]}") from exc
        return text.strip(), data.get("usage", {}), response.headers.get("x-request-id")
    raise AssertionError("unreachable")


def successful_ids(path):
    ids = set()
    if path.exists():
        with path.open(encoding="utf-8") as file:
            for line in file:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("sample_id") and not row.get("api_error"):
                    ids.add(str(row["sample_id"]))
    return ids


def run_configuration(tag, temperature, max_new_tokens):
    output_path = OUTPUT_DIR / f"{tag}.jsonl"
    completed = successful_ids(output_path)
    session = requests.Session()
    print(f"\n=== {tag}: temperature={temperature}, max_new_tokens={max_new_tokens} ===", flush=True)
    with INPUT_PATH.open(encoding="utf-8") as source, output_path.open("a", encoding="utf-8") as output:
        for index, line in enumerate(source):
            if LIMIT is not None and index >= LIMIT:
                break
            try:
                sample = json.loads(line)
            except json.JSONDecodeError as exc:
                print(f"Skipping invalid JSON on line {index + 1}: {exc}")
                continue
            current_id = str(sample.get("diff_id", f"idx_{index}"))
            if current_id in completed:
                continue
            target = sample.get(INPUT_FIELD, "")
            if not target:
                print(f"Skipping empty input: {current_id}")
                continue
            print(f"[{index + 1}] {current_id}", flush=True)
            started = time.perf_counter()
            result = dict(sample)
            result["sample_id"] = current_id
            try:
                generated, usage, request_id = request_completion(session, build_prompt(target), temperature, max_new_tokens)
                reasoning = usage.get("reasoning_tokens", 0) or 0
                completion = usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0
                result.update(generated_msg=generated, generation_time=time.perf_counter()-started,
                    input_token_count=usage.get("prompt_tokens", usage.get("input_tokens")), reasoning_token_count=reasoning,
                    output_token_count=completion, api_usage=usage, api_request_id=request_id, model=MODEL,
                    temperature=temperature, max_new_tokens=max_new_tokens)
                print(f"    tokens: reasoning={reasoning}, completion={completion}, generated_total={reasoning + completion}", flush=True)
            except Exception as exc:
                result["api_error"] = str(exc)
                result["generation_time"] = time.perf_counter() - started
                print(f"API error for {current_id}: {exc}")
            output.write(json.dumps(result, ensure_ascii=False) + "\n")
            output.flush()


def configurations():
    runs = [("baseline", DEFAULT_TEMPERATURE, DEFAULT_MAX_NEW_TOKENS)]
    runs += [(f"temperature_{v:g}", v, DEFAULT_MAX_NEW_TOKENS) for v in TEMPERATURE_LIST if v != DEFAULT_TEMPERATURE]
    runs += [(f"max_new_tokens_{v}", DEFAULT_TEMPERATURE, v) for v in MAX_NEW_TOKENS_LIST if v != DEFAULT_MAX_NEW_TOKENS]
    return runs


def main():
    if API_KEY == "" or not API_KEY.strip():
        raise SystemExit("Set API_KEY first.")
    if not INPUT_PATH.is_file():
        raise SystemExit(f"Input file does not exist: {INPUT_PATH}")
    if any(not 0.5 <= v <= 1.0 for v in TEMPERATURE_LIST) or not 0.5 <= DEFAULT_TEMPERATURE <= 1.0:
        raise SystemExit("Every temperature must be between 0.5 and 1.0.")
    if any(v <= 0 for v in MAX_NEW_TOKENS_LIST):
        raise SystemExit("Every max_new_tokens value must be positive.")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    runs = configurations()
    print(f"Running {len(runs)} configurations:")
    for tag, temperature, max_new_tokens in runs:
        print(f"  {tag}: temperature={temperature}, max_new_tokens={max_new_tokens}")
    for tag, temperature, max_new_tokens in runs:
        run_configuration(tag, temperature, max_new_tokens)
    print("\nAll configurations finished.")


if __name__ == "__main__":
    main()
