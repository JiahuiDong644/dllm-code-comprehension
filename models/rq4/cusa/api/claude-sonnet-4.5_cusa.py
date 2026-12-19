"""Run Claude Sonnet 4.5 CUSA with a user-configured Anthropic-compatible endpoint."""

import os
import json
import random
import time
from pathlib import Path

import requests


API_KEY = os.environ["API_KEY"]
API_URL = os.environ["API_ENDPOINT"]
MODEL = "anthropic/claude-sonnet-4.5"

INPUT_DIR = Path(os.environ["INPUT_DIR"])
OUTPUT_DIR = Path(os.environ["OUTPUT_DIR"])
TEMPERATURE = 0.0
TIMEOUT_SECONDS = 900
MAX_RETRIES = 6
# Change to a positive integer for a small test per input file; None runs all samples.
LIMIT = None

INPUT_FILES = (
    "1k.json",
    "2k.json",
    "3k.json",
    "4k.json",
    "5k.json",
    "6k.json",
    "7k.json",
    "8k.json",
    "16k.json",
    "32k.json",
    "40k.json",
    "48k.json",
    "56k.json",
    "64k_plus.json",
)


def wait_before_retry(attempt, retry_after=None):
    try:
        delay = float(retry_after) if retry_after else min(60.0, 2**attempt)
    except (TypeError, ValueError):
        delay = min(60.0, 2**attempt)
    time.sleep(delay + random.uniform(0, 0.5))


def response_text(data):
    content = data.get("content")
    if not isinstance(content, list):
        raise RuntimeError(
            "Unexpected API response: "
            f"{json.dumps(data, ensure_ascii=False)[:4000]}"
        )
    return "".join(
        block.get("text", "")
        for block in content
        if isinstance(block, dict) and block.get("type") == "text"
    )


def request_completion(session, prompt, max_tokens):
    """Send the complete prompt without enabling extended thinking."""
    headers = {
        "x-api-key": API_KEY,
        "anthropic-version": "2023-06-01",
        "Content-Type": "application/json",
    }
    payload = {
        "model": MODEL,
        "max_tokens": max_tokens,
        "temperature": TEMPERATURE,
        "messages": [{"role": "user", "content": prompt}],
    }

    for attempt in range(MAX_RETRIES + 1):
        try:
            response = session.post(
                API_URL,
                headers=headers,
                json=payload,
                timeout=TIMEOUT_SECONDS,
            )
        except requests.RequestException as exc:
            if attempt == MAX_RETRIES:
                raise RuntimeError(f"Network request failed: {exc}") from exc
            wait_before_retry(attempt)
            continue

        if (response.status_code == 429 or response.status_code >= 500) and attempt < MAX_RETRIES:
            wait_before_retry(attempt, response.headers.get("Retry-After"))
            continue
        if not response.ok:
            raise RuntimeError(
                f"API HTTP {response.status_code}: {response.text[:4000]}"
            )

        try:
            data = response.json()
        except requests.JSONDecodeError as exc:
            raise RuntimeError(
                f"API returned non-JSON content: {response.text[:4000]}"
            ) from exc
        return (
            response_text(data),
            data.get("usage", {}),
            response.headers.get("request-id")
            or response.headers.get("x-request-id")
            or data.get("id"),
            data.get("stop_reason"),
        )

    raise AssertionError("unreachable")


def load_json_array(path):
    with path.open("r", encoding="utf-8") as file:
        rows = json.load(file)
    if not isinstance(rows, list):
        raise ValueError(f"Expected a JSON array: {path}")
    return rows


def save_json_array(path, rows):
    """Atomically save results after every processed sample."""
    temporary_path = path.with_suffix(".json.tmp")
    with temporary_path.open("w", encoding="utf-8", newline="\n") as file:
        json.dump(rows, file, ensure_ascii=False, indent=2)
        file.write("\n")
    temporary_path.replace(path)


def sample_id(sample, index):
    return str(sample["id"]) if "id" in sample else f"idx_{index}"


def run_input_file(session, filename):
    input_path = INPUT_DIR / filename
    output_path = OUTPUT_DIR / f"{input_path.stem}_generated.json"
    all_samples = load_json_array(input_path)
    samples = all_samples if LIMIT is None else all_samples[:LIMIT]
    results = load_json_array(output_path) if output_path.exists() else []

    positions = {
        str(row["sample_id"]): index
        for index, row in enumerate(results)
        if isinstance(row, dict) and row.get("sample_id") is not None
    }
    completed = {
        str(row["sample_id"])
        for row in results
        if isinstance(row, dict)
        and row.get("sample_id") is not None
        and "generated_answer" in row
        and not row.get("api_error")
    }

    print(f"\n=== {filename}: {len(samples)} samples ===", flush=True)
    for index, sample in enumerate(samples):
        if not isinstance(sample, dict):
            print(f"[{index + 1}/{len(samples)}] skipping non-object sample")
            continue

        current_id = sample_id(sample, index)
        if current_id in completed:
            print(f"[{index + 1}/{len(samples)}] completed: {current_id}")
            continue

        result = dict(sample)
        result.update(
            sample_id=current_id,
            source_file=filename,
            model=MODEL,
            temperature=TEMPERATURE,
            extended_thinking=False,
        )
        prompt = sample.get("prompt")
        ans_length = sample.get("ans_length")

        if not isinstance(prompt, str):
            result["api_error"] = "prompt is missing or is not a string"
        elif not isinstance(ans_length, int) or isinstance(ans_length, bool) or ans_length <= 0:
            result["api_error"] = "ans_length must be a positive integer"
        else:
            result["max_tokens"] = ans_length
            result["prompt_character_count"] = len(prompt)
            print(
                f"[{index + 1}/{len(samples)}] id={current_id} "
                f"prompt_chars={len(prompt)} max_tokens={ans_length}",
                flush=True,
            )
            started = time.perf_counter()
            try:
                answer, usage, request_id, stop_reason = request_completion(
                    session, prompt, ans_length
                )
                result.update(
                    generated_answer=answer,
                    generation_time=time.perf_counter() - started,
                    input_token_count=usage.get("input_tokens"),
                    output_token_count=usage.get("output_tokens"),
                    api_usage=usage,
                    api_request_id=request_id,
                    stop_reason=stop_reason,
                )
                print(
                    f"    success: input_tokens={result['input_token_count']}, "
                    f"output_tokens={result['output_token_count']}, "
                    f"stop_reason={stop_reason}, output_chars={len(answer)}",
                    flush=True,
                )
            except Exception as exc:
                result["api_error"] = f"{type(exc).__name__}: {exc}"
                result["generation_time"] = time.perf_counter() - started
                print(f"    API error: {result['api_error']}", flush=True)

        if current_id in positions:
            results[positions[current_id]] = result
        else:
            positions[current_id] = len(results)
            results.append(result)
        save_json_array(output_path, results)

    print(f"Saved: {output_path}", flush=True)


def validate_settings():
    if API_KEY == "" or not API_KEY.strip():
        raise SystemExit("Set API_KEY first.")
    if not INPUT_DIR.is_dir():
        raise SystemExit(f"Input directory does not exist: {INPUT_DIR}")
    missing = [name for name in INPUT_FILES if not (INPUT_DIR / name).is_file()]
    if missing:
        raise SystemExit(f"Missing input files: {', '.join(missing)}")


def main():
    validate_settings()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    for filename in INPUT_FILES:
        run_input_file(session, filename)
    print("\nAll CUSA input files finished.", flush=True)


if __name__ == "__main__":
    main()
