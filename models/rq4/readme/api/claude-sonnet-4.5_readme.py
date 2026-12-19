"""Run the Claude Sonnet 4.5 README-generation experiment."""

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
# Change to a positive integer for a small test per bucket; None runs all samples.
LIMIT = None

# Each bucket uses its upper boundary. The input and output are not locally truncated.
FILE_CONFIGS = (
    ("under_1k.json", 1024),
    ("1k.json", 2048),
    ("2k.json", 3072),
    ("3k.json", 4096),
    ("4k.json", 5120),
    ("5k.json", 6144),
    ("6k.json", 7168),
    ("7k.json", 8192),
    ("8k.json", 16384),
    ("16k.json", 32768),
    ("32k.json", 40960),
    ("40k.json", 49152),
)

PROMPT_TEMPLATE = """You are given a repository evidence card extracted from a real GitHub repository.
Generate a complete README.md for this repository.

Requirements:
1. The README must be factual and grounded only in the provided repository evidence.
2. Do not invent commands, APIs, files, dependencies, badges, links, or features that are not supported by the evidence.
3. Use a clear Markdown structure with headings and code blocks where appropriate.
4. Target output length: approximately {target_length} tokens.

Repository Evidence Card:
{repo_evidence_card}

Now generate README.md:"""


def build_prompt(repo_content, target_length):
    return PROMPT_TEMPLATE.format(
        target_length=target_length,
        repo_evidence_card=repo_content,
    )


def backoff(attempt, retry_after=None):
    try:
        delay = float(retry_after) if retry_after else min(60.0, 2**attempt)
    except (TypeError, ValueError):
        delay = min(60.0, 2**attempt)
    time.sleep(delay + random.uniform(0, 0.5))


def extract_text(data):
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


def request_readme(session, prompt, max_tokens):
    """Request a README without enabling extended thinking."""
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
            backoff(attempt)
            continue

        if (response.status_code == 429 or response.status_code >= 500) and attempt < MAX_RETRIES:
            backoff(attempt, response.headers.get("Retry-After"))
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
            extract_text(data),
            data.get("usage", {}),
            response.headers.get("request-id")
            or response.headers.get("x-request-id")
            or data.get("id"),
            data.get("stop_reason"),
        )

    raise AssertionError("unreachable")


def load_array(path):
    with path.open("r", encoding="utf-8") as file:
        value = json.load(file)
    if not isinstance(value, list):
        raise ValueError(f"Expected a JSON array: {path}")
    return value


def save_array(path, rows):
    """Save after every response using atomic replacement."""
    temporary = path.with_suffix(".json.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as file:
        json.dump(rows, file, ensure_ascii=False, indent=2)
        file.write("\n")
    temporary.replace(path)


def get_id(sample, index):
    name = str(sample.get("repo_name", ""))
    commit = str(sample.get("repo_commit", ""))
    return f"{name}@{commit}" if name or commit else f"idx_{index}"


def run_file(session, filename, max_tokens):
    input_path = INPUT_DIR / filename
    output_path = OUTPUT_DIR / f"{input_path.stem}_generated.json"
    all_samples = load_array(input_path)
    samples = all_samples if LIMIT is None else all_samples[:LIMIT]
    results = load_array(output_path) if output_path.exists() else []

    positions = {
        str(row["sample_id"]): index
        for index, row in enumerate(results)
        if isinstance(row, dict) and row.get("sample_id")
    }
    completed = {
        str(row["sample_id"])
        for row in results
        if isinstance(row, dict)
        and row.get("sample_id")
        and "generated_readme" in row
        and not row.get("api_error")
    }
    print(
        f"\n=== {filename}: {len(samples)} samples, max_tokens={max_tokens} ===",
        flush=True,
    )

    for index, sample in enumerate(samples):
        if not isinstance(sample, dict):
            print(f"[{index + 1}/{len(samples)}] skipping non-object sample")
            continue

        current_id = get_id(sample, index)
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
            target_length=max_tokens,
            max_tokens=max_tokens,
        )
        evidence = sample.get("repo_content")
        if not isinstance(evidence, str):
            result["api_error"] = "repo_content is missing or is not a string"
        else:
            prompt = build_prompt(evidence, max_tokens)
            result["prompt_character_count"] = len(prompt)
            print(
                f"[{index + 1}/{len(samples)}] {current_id} "
                f"prompt_chars={len(prompt)} max_tokens={max_tokens}",
                flush=True,
            )
            started = time.perf_counter()
            try:
                readme, usage, request_id, stop_reason = request_readme(
                    session, prompt, max_tokens
                )
                result.update(
                    generated_readme=readme,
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
                    f"stop_reason={stop_reason}, output_chars={len(readme)}",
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
        save_array(output_path, results)

    print(f"Saved: {output_path}", flush=True)


def validate_settings():
    if API_KEY == "" or not API_KEY.strip():
        raise SystemExit("Set API_KEY first.")
    if not INPUT_DIR.is_dir():
        raise SystemExit(f"Input directory does not exist: {INPUT_DIR}")
    missing = [name for name, _ in FILE_CONFIGS if not (INPUT_DIR / name).is_file()]
    if missing:
        raise SystemExit(f"Missing input files: {', '.join(missing)}")


def main():
    validate_settings()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    for filename, max_tokens in FILE_CONFIGS:
        run_file(session, filename, max_tokens)
    print("\nAll README files finished.", flush=True)


if __name__ == "__main__":
    main()
