# -*- coding: utf-8 -*-
"""Quantify Markdown-format preferences and their effect on README readability.

The analysis keeps the benchmark's original Flesch implementation, then adds a
structure-aware counterfactual in which Markdown table rows and list items count
as sentence boundaries.  Mercury runs are reported separately; their aggregate
is the mean and sample standard deviation across the three runs.
"""

from __future__ import annotations

import csv
import json
import math
import re
import statistics
from collections import Counter
from pathlib import Path


import os
BASE = Path(os.environ["README_SOURCE"])
DATASETS = {
    "Claude": BASE / "claude-sonnet-4.5",
    "Mercury-1": BASE / "mercury2-1",
    "Mercury-2": BASE / "mercury2-2",
    "Mercury-3": BASE / "mercury2-3",
}

SAMPLE_CSV = BASE / "format_readability_samples.csv"
SUMMARY_CSV = BASE / "format_readability_summary.csv"
REPORT_MD = BASE / "format_readability_report.md"

WORD_RE = re.compile(r"[a-zA-Z0-9_]+")
UNORDERED_RE = re.compile(r"^\s*[-*+]\s+\S")
ORDERED_RE = re.compile(r"^\s*\d+[.)]\s+\S")
TABLE_SEPARATOR_CELL_RE = re.compile(r"^:?-{3,}:?$")


def load_samples(directory: Path):
    for path in sorted(directory.rglob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        items = data if isinstance(data, list) else [data]
        bucket = path.stem.removesuffix("_generated")
        for item in items:
            if not isinstance(item, dict) or item.get("api_error"):
                continue
            text = item.get("generated_readme")
            if isinstance(text, str) and text.strip():
                yield {
                    "repo_commit": str(item.get("repo_commit", "")),
                    "bucket": bucket,
                    "text": text.strip(),
                }


def table_cells(line: str):
    stripped = line.strip()
    if "|" not in stripped:
        return []
    return [cell.strip() for cell in stripped.strip("|").split("|")]


def is_table_separator(line: str) -> bool:
    cells = table_cells(line)
    return len(cells) >= 2 and all(TABLE_SEPARATOR_CELL_RE.fullmatch(c) for c in cells)


def table_line_indexes(lines: list[str]) -> set[int]:
    indexes: set[int] = set()
    for index, line in enumerate(lines):
        if not is_table_separator(line) or index == 0:
            continue
        previous = table_cells(lines[index - 1])
        if len(previous) < 2:
            continue
        indexes.update((index - 1, index))
        cursor = index + 1
        while cursor < len(lines) and len(table_cells(lines[cursor])) >= 2:
            indexes.add(cursor)
            cursor += 1
    return indexes


def approximate_syllables(word: str) -> int:
    word = word.lower()
    if not word:
        return 0
    count = 0
    previous_vowel = False
    for char in word:
        is_vowel = char in "aeiouy"
        if is_vowel and not previous_vowel:
            count += 1
        previous_vowel = is_vowel
    if word.endswith("e") and count > 1:
        count -= 1
    return max(1, count)


def normalize_for_words(text: str) -> str:
    text = text.replace("\r", "\n").replace("\t", " ")
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"`+", " ", text)
    text = re.sub(r"[#*_=-]+", " ", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def flesch(text: str) -> float:
    sentences = [part.strip() for part in re.split(r"[.!?]+", text) if part.strip()]
    words = WORD_RE.findall(normalize_for_words(text))
    if not words or not sentences:
        return 0.0
    score = 206.835 - 1.015 * (len(words) / len(sentences))
    score -= 84.6 * (sum(approximate_syllables(w) for w in words) / len(words))
    return max(0.0, min(100.0, score)) / 100.0


def structure_aware_text(
    text: str, table_indexes: set[int], *, fix_tables: bool = True, fix_lists: bool = True
) -> str:
    """Make Markdown block boundaries visible to the original sentence splitter."""
    output = []
    for index, line in enumerate(text.splitlines()):
        if fix_tables and is_table_separator(line):
            continue
        is_list = bool(UNORDERED_RE.match(line) or ORDERED_RE.match(line))
        if fix_tables and index in table_indexes:
            line = " ".join(table_cells(line))
        boundary = (fix_tables and index in table_indexes) or (fix_lists and is_list)
        if boundary and line.strip():
            line = re.sub(r"[.!?]+\s*$", "", line.rstrip()) + "."
        output.append(line)
    return "\n".join(output)


def analyze_sample(model: str, sample: dict) -> dict:
    text = sample["text"]
    lines = text.splitlines()
    table_indexes = table_line_indexes(lines)
    unordered = sum(bool(UNORDERED_RE.match(line)) for line in lines)
    ordered = sum(bool(ORDERED_RE.match(line)) for line in lines)
    has_table = bool(table_indexes)
    has_bullets = (unordered + ordered) > 0
    if has_table and has_bullets:
        category = "both"
    elif has_table:
        category = "table_only"
    elif has_bullets:
        category = "bullet_only"
    else:
        category = "neither"
    original = flesch(text)
    table_aware = flesch(structure_aware_text(text, table_indexes, fix_tables=True, fix_lists=False))
    list_aware = flesch(structure_aware_text(text, table_indexes, fix_tables=False, fix_lists=True))
    adjusted = flesch(structure_aware_text(text, table_indexes, fix_tables=True, fix_lists=True))
    return {
        "model": model,
        "repo_commit": sample["repo_commit"],
        "bucket": sample["bucket"],
        "has_table": int(has_table),
        "has_bullets": int(has_bullets),
        "format_category": category,
        "table_rows": sum(i in table_indexes and not is_table_separator(lines[i]) for i in range(len(lines))),
        "bullet_items": unordered + ordered,
        "readability_original": original,
        "readability_table_aware": table_aware,
        "readability_table_delta": table_aware - original,
        "readability_list_aware": list_aware,
        "readability_list_delta": list_aware - original,
        "readability_structure_aware": adjusted,
        "readability_delta": adjusted - original,
    }


def mean(values):
    return statistics.fmean(values) if values else math.nan


def summarize(model: str, rows: list[dict]) -> dict:
    total = len(rows)
    counts = Counter(row["format_category"] for row in rows)
    tables = [row for row in rows if row["has_table"]]
    no_tables = [row for row in rows if not row["has_table"]]
    bullets = [row for row in rows if row["has_bullets"]]
    return {
        "model": model,
        "n": total,
        "table_n": len(tables),
        "table_share": len(tables) / total,
        "bullet_n": len(bullets),
        "bullet_share": len(bullets) / total,
        "table_only_share": counts["table_only"] / total,
        "bullet_only_share": counts["bullet_only"] / total,
        "both_share": counts["both"] / total,
        "neither_share": counts["neither"] / total,
        "readability_original": mean([r["readability_original"] for r in rows]),
        "avg_table_rows": mean([r["table_rows"] for r in rows]),
        "avg_bullet_items": mean([r["bullet_items"] for r in rows]),
        "readability_table_aware": mean([r["readability_table_aware"] for r in rows]),
        "readability_table_delta": mean([r["readability_table_delta"] for r in rows]),
        "readability_list_aware": mean([r["readability_list_aware"] for r in rows]),
        "readability_list_delta": mean([r["readability_list_delta"] for r in rows]),
        "readability_structure_aware": mean([r["readability_structure_aware"] for r in rows]),
        "readability_delta": mean([r["readability_delta"] for r in rows]),
        "table_readability_original": mean([r["readability_original"] for r in tables]),
        "non_table_readability_original": mean([r["readability_original"] for r in no_tables]),
        "table_readability_delta": mean([r["readability_delta"] for r in tables]),
    }


def mercury_aggregate(summaries: list[dict]) -> dict:
    fields = [key for key in summaries[0] if key not in {"model", "n", "table_n", "bullet_n"}]
    result = {"model": "Mercury mean", "n": summaries[0]["n"]}
    for field in fields:
        values = [row[field] for row in summaries]
        result[field] = mean(values)
        result[field + "_sd"] = statistics.stdev(values)
    return result


def pct(value):
    return f"{100 * value:.1f}%"


def fmt(value):
    return "NA" if math.isnan(value) else f"{value:.4f}"


def write_report(summaries: list[dict], aggregate: dict):
    claude = next(row for row in summaries if row["model"] == "Claude")
    mercury_runs = [row for row in summaries if row["model"].startswith("Mercury-")]
    table_share_sd = aggregate["table_share_sd"]
    bullet_share_sd = aggregate["bullet_share_sd"]
    original_gap = aggregate["readability_original"] - claude["readability_original"]
    adjusted_gap = aggregate["readability_structure_aware"] - claude["readability_structure_aware"]
    attenuation = abs(original_gap) - abs(adjusted_gap)
    lines = [
        "# 可读性指标差异的定量归因",
        "",
        "## 明确目标",
        "",
        "验证 Mercury（扩散模型）与 Claude（自回归模型）的可读性得分差异，是否以及在多大程度上由 Markdown 格式偏好和现有切句算法共同造成。核心证据包括：输出级表格/列表采用率、原始与结构感知可读性分差异，以及 Mercury 三次重复实验的稳定性。",
        "",
        "## 统计口径",
        "",
        "- 分母：无 `api_error` 且 `generated_readme` 非空的完整输出；每组 119 个样本。",
        "- 表格：至少包含一行 Markdown 表头及紧随其后的 `---` 分隔行。",
        "- 项目符号：至少包含一个无序或有序 Markdown 列表项。",
        "- 原始分：完全复现 benchmark 的 `[.!?]+` 切句逻辑。",
        "- 反事实分：分别将表格数据行、列表项的换行视为句界，并另算两者同时修正的结构感知分；其余 Flesch 公式不变。",
        "- Mercury：三个 run 分别计算，再报告 run 间均值和样本标准差；Claude 只有一次实验，不报告方差。",
        "",
        "## 结果",
        "",
        "| 模型/实验 | n | 表格占比 | 平均表格行 | 平均列表项 | 原始可读性 | 仅表格修正增量 | 仅列表修正增量 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summaries:
        lines.append(
            f"| {row['model']} | {row['n']} | {pct(row['table_share'])} | {row['avg_table_rows']:.1f} | "
            f"{row['avg_bullet_items']:.1f} | {fmt(row['readability_original'])} | "
            f"{fmt(row['readability_table_delta'])} | {fmt(row['readability_list_delta'])} |"
        )
    lines.append(
        f"| Mercury 均值±SD | {aggregate['n']} | {pct(aggregate['table_share'])}±{pct(table_share_sd)} | "
        f"{aggregate['avg_table_rows']:.1f}±{aggregate['avg_table_rows_sd']:.1f} | "
        f"{aggregate['avg_bullet_items']:.1f}±{aggregate['avg_bullet_items_sd']:.1f} | "
        f"{fmt(aggregate['readability_original'])}±{fmt(aggregate['readability_original_sd'])} | "
        f"{fmt(aggregate['readability_table_delta'])}±{fmt(aggregate['readability_table_delta_sd'])} | "
        f"{fmt(aggregate['readability_list_delta'])}±{fmt(aggregate['readability_list_delta_sd'])} |"
    )
    lines += [
        "",
        "## 归因解读",
        "",
        f"- Mercury 的表格采用率为 {pct(aggregate['table_share'])}（三次实验 SD {pct(table_share_sd)}），Claude 为 {pct(claude['table_share'])}。",
        f"- Mercury 的列表采用率为 {pct(aggregate['bullet_share'])}（三次实验 SD {pct(bullet_share_sd)}），Claude 为 {pct(claude['bullet_share'])}。",
        f"- 每篇输出平均表格数据行：Mercury {aggregate['avg_table_rows']:.1f}，Claude {claude['avg_table_rows']:.1f}；平均列表项：Mercury {aggregate['avg_bullet_items']:.1f}，Claude {claude['avg_bullet_items']:.1f}。",
        f"- 仅修正表格行边界时，Mercury 平均变化 {aggregate['readability_table_delta']:+.4f}，Claude {claude['readability_table_delta']:+.4f}；仅修正列表项时，Mercury {aggregate['readability_list_delta']:+.4f}，Claude {claude['readability_list_delta']:+.4f}。",
        f"- 原始可读性差（Mercury − Claude）为 {original_gap:+.4f}；结构感知后为 {adjusted_gap:+.4f}。两模型绝对差缩小 {attenuation:+.4f}。",
        f"- 含表格的 Mercury 输出经结构修正后平均增加 {aggregate['table_readability_delta']:.4f}，Claude 含表格输出平均增加 {claude['table_readability_delta']:.4f}。",
        "",
        "注意：现有代码并不会把逗号或竖线当成句末。偏差来自相反方向：表格行和列表项的换行未被视作句界，使结构化内容被合并成长句。因而结论应表述为“格式偏好与切句规则交互导致指标偏差”，而不是“分隔符被当作句号”。",
        "",
    ]
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


def write_csv(path: Path, rows: list[dict]):
    fields = list(rows[0])
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main():
    all_rows = []
    summaries = []
    for model, directory in DATASETS.items():
        rows = [analyze_sample(model, sample) for sample in load_samples(directory)]
        if not rows:
            raise RuntimeError(f"No valid samples found in {directory}")
        all_rows.extend(rows)
        summaries.append(summarize(model, rows))
    aggregate = mercury_aggregate([row for row in summaries if row["model"].startswith("Mercury-")])
    write_csv(SAMPLE_CSV, all_rows)
    write_csv(SUMMARY_CSV, summaries + [aggregate])
    write_report(summaries, aggregate)
    print(f"Wrote {SAMPLE_CSV.name}, {SUMMARY_CSV.name}, and {REPORT_MD.name}")


if __name__ == "__main__":
    main()
