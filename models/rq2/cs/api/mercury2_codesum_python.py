"""Self-contained Mercury 1 / code summarization / Python experiment."""

import os
import json
import random
import time
from pathlib import Path

import requests


# Paste your API key here. No environment variable or other project file is needed.
API_KEY = os.environ["API_KEY"]
API_URL = os.environ["API_ENDPOINT"]
MODEL = "mercury-2"

TEMPERATURE_LIST = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
MAX_NEW_TOKENS_LIST = (64, 128, 512, 1024)
DEFAULT_TEMPERATURE = 0.75
DEFAULT_MAX_NEW_TOKENS = 256

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(os.environ["INPUT_DIR"]).resolve()
INPUT_PATH = PROJECT_ROOT /  "codesum_python_sample.jsonl"
OUTPUT_DIR = Path(os.environ["OUTPUT_DIR"])
INPUT_FIELD = "perturbed_code"

TIMEOUT_SECONDS = 180
MAX_RETRIES = 6
# Change to 1 for a one-sample API test; None runs the complete dataset.
LIMIT =None

EXAMPLE_CODE = """def mean(self, axis=None, keepdims=False):
    return self._stat(axis, name='mean', keepdims=keepdims)"""
EXAMPLE_SUMMARY = "Return the mean of the array over the given axis."


def build_prompt(code):
    return [
        {
            "role": "system",
            "content": (
                "# TASK\n"
                "# You are a programmer who wrote the TARGET CODE below. "
                "Write a one-line summary comment for the TARGET CODE.\n"
                "# Do not describe code from EXAMPLE CODE."
            ),
        },
        {
            "role": "user",
            "content": (
                "# EXAMPLE CODE\n"
                f"{EXAMPLE_CODE}\n"
                "# Code summary:"
            ),
        },
        {
            "role": "assistant",
            "content": EXAMPLE_SUMMARY,
        },
        {
            "role": "user",
            "content": (
                "# END EXAMPLE\n\n"
                "# TARGET CODE\n"
                f"{code}\n"
                "# Code summary:"
            ),
        },
    ]


def wait_before_retry(attempt, retry_after):
    try:
        delay = float(retry_after) if retry_after else min(60.0, 2**attempt)
    except ValueError:
        delay = min(60.0, 2**attempt)
    time.sleep(delay + random.uniform(0, 0.5))


def request_completion(session, prompt, temperature, max_new_tokens):
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": MODEL,
        # Old prompt payload:
        # "messages": [{"role": "user", "content": prompt}],
        "messages": prompt,
        "temperature": temperature,
        # In the Chat Completions API, max_tokens is the output-length field.
        "max_tokens": max_new_tokens,
        "reasoning_effort": "instant",
        # "reasoning_effort": "medium",
        "stream": False,
    }

    for attempt in range(MAX_RETRIES + 1):
        try:
            response = session.post(
                API_URL, headers=headers, json=payload, timeout=TIMEOUT_SECONDS
            )
        except requests.RequestException as exc:
            if attempt == MAX_RETRIES:
                raise RuntimeError(f"Network request failed: {exc}") from exc
            wait_before_retry(attempt, None)
            continue

        if (response.status_code == 429 or response.status_code >= 500) and attempt < MAX_RETRIES:
            wait_before_retry(attempt, response.headers.get("Retry-After"))
            continue
        if not response.ok:
            raise RuntimeError(
                f"API HTTP {response.status_code}: {response.text[:1000]}"
            )

        data = response.json()
        try:
            text = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(
                f"Unexpected API response: {json.dumps(data)[:1000]}"
            ) from exc
        return (
            text.strip(),
            data.get("usage", {}),
            response.headers.get("x-request-id"),
        )

    raise AssertionError("unreachable")


def sample_id(sample, index):
    if sample.get("sha") and sample.get("path"):
        return f'{sample["sha"]}:{sample["path"]}'
    if "diff_id" in sample:
        return str(sample["diff_id"])
    return f"idx_{index}"


def successful_ids(output_path):
    """Support resuming an interrupted configuration without duplicate calls."""
    ids = set()
    if not output_path.exists():
        return ids
    with output_path.open("r", encoding="utf-8") as output_file:
        for line in output_file:
            try:
                result = json.loads(line)
            except json.JSONDecodeError:
                continue
            if result.get("sample_id") and not result.get("api_error"):
                ids.add(str(result["sample_id"]))
    return ids


def run_configuration(tag, temperature, max_new_tokens):
    output_path = OUTPUT_DIR / f"{tag}.jsonl"
    completed = successful_ids(output_path)
    session = requests.Session()
    print(
        f"\n=== {tag}: temperature={temperature}, "
        f"max_new_tokens={max_new_tokens} ===",
        flush=True,
    )

    with INPUT_PATH.open("r", encoding="utf-8") as input_file, output_path.open(
        "a", encoding="utf-8"
    ) as output_file:
        for index, line in enumerate(input_file):
            if LIMIT is not None and index >= LIMIT:
                break
            try:
                sample = json.loads(line)
            except json.JSONDecodeError as exc:
                print(f"Skipping invalid JSON on line {index + 1}: {exc}")
                continue

            current_id = sample_id(sample, index)
            if current_id in completed:
                continue
            code = sample.get(INPUT_FIELD, "")
            if not code:
                print(f"Skipping empty input: {current_id}")
                continue

            print(f"[{index + 1}] {current_id}", flush=True)
            started = time.perf_counter()
            result = dict(sample)
            result["sample_id"] = current_id
            try:
                generated, usage, request_id = request_completion(
                    session, build_prompt(code), temperature, max_new_tokens
                )
                result.update(
                    generated_msg=generated,
                    generation_time=time.perf_counter() - started,
                    input_token_count=usage.get(
                        "prompt_tokens", usage.get("input_tokens")
                    ),
                    reasoning_token_count=usage.get("reasoning_tokens", 0),
                    output_token_count=usage.get(
                        "completion_tokens", usage.get("output_tokens")
                    ),
                    api_usage=usage,
                    api_request_id=request_id,
                    model=MODEL,
                    temperature=temperature,
                    max_new_tokens=max_new_tokens,
                )
                reasoning_tokens = usage.get("reasoning_tokens", 0) or 0
                completion_tokens = (
                    usage.get("completion_tokens", usage.get("output_tokens", 0))
                    or 0
                )
                print(
                    f"    tokens: reasoning={reasoning_tokens}, "
                    f"completion={completion_tokens}, "
                    f"generated_total={reasoning_tokens + completion_tokens}",
                    flush=True,
                )
            except Exception as exc:
                result["api_error"] = str(exc)
                result["generation_time"] = time.perf_counter() - started
                print(f"API error for {current_id}: {exc}")

            output_file.write(json.dumps(result, ensure_ascii=False) + "\n")
            output_file.flush()


def configurations():
    """Baseline, temperature sweep, then length sweep (one variable at a time)."""
    runs = [("baseline", DEFAULT_TEMPERATURE, DEFAULT_MAX_NEW_TOKENS)]
    runs.extend(
        (f"temperature_{value:g}", value, DEFAULT_MAX_NEW_TOKENS)
        for value in TEMPERATURE_LIST
        if value != DEFAULT_TEMPERATURE
    )
    runs.extend(
        (f"max_new_tokens_{value}", DEFAULT_TEMPERATURE, value)
        for value in MAX_NEW_TOKENS_LIST
        if value != DEFAULT_MAX_NEW_TOKENS
    )
    return runs


def validate_settings():
    if API_KEY == "" or not API_KEY.strip():
        raise SystemExit("Set API_KEY first.")
    if not INPUT_PATH.is_file():
        raise SystemExit(f"Input file does not exist: {INPUT_PATH}")
    if any(not 0.5 <= value <= 1.0 for value in TEMPERATURE_LIST):
        raise SystemExit("Every temperature must be between 0.5 and 1.0.")
    if not 0.5 <= DEFAULT_TEMPERATURE <= 1.0:
        raise SystemExit("DEFAULT_TEMPERATURE must be between 0.5 and 1.0.")
    if any(value <= 0 for value in MAX_NEW_TOKENS_LIST):
        raise SystemExit("Every max_new_tokens value must be positive.")


def main():
    validate_settings()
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
