"""Build docs/detail_data.json from the detailed README leaderboards.

The public compact leaderboard intentionally stays small.  This generator
structures the existing per-subject and per-dimension README tables for the
full-viewport leaderboard without requiring historical raw outputs.
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path

README = Path("README.md")
OUTPUT = Path("docs/detail_data.json")

DISPLAY_NAMES = {
    "gpt-6-astra": "GPT-6 Astra",
    "gemini-2.5-pro": "Gemini 2.5 Pro",
    "gemini-3-pro-preview": "Gemini 3.0 Pro (Preview)",
    "gpt-5": "GPT-5",
    "claude-sonnet-4-0": "Claude Sonnet 4",
    "claude-opus-4-1": "Claude Opus 4.1",
    "gpt-5.2": "GPT-5.2",
    "gpt-5.1": "GPT-5.1",
    "gpt-4.1": "GPT-4.1",
    "gpt-5.4": "GPT-5.4",
    "gemini-2.5-flash": "Gemini 2.5 Flash",
    "gpt-oss-20b": "gpt-oss-20b",
    "gpt-oss-120b": "gpt-oss-120b",
    "llama4-scout": "llama4:scout",
    "llava-13b": "llava-v1.6:13b",
    "llava-7b": "llava-v1.6:7b",
    "frequent_choice": "Frequent Choice",
    "stratified_random_choice": "Stratified Random Choice",
    "deepseek-vl2": "deepseek-vl2",
    "random_choice": "Random Choice",
}

SUBJECT_LABELS = {
    "Architectural_Planning": "Architectural Planning",
    "Building_System": "Building System",
    "Comprehensive_Understanding": "Comprehensive Understanding",
    "Construction_Management": "Construction Management",
    "Domain_Reasoning": "Domain Reasoning",
    "Drawing_Interpretation": "Drawing Interpretation",
    "Interior": "Interior",
    "Materials": "Materials",
    "Safety_Management": "Safety Management",
    "Standard_Nomenclature": "Standard Nomenclature",
    "Structural_Engineering": "Structural Engineering",
}

DIMENSION_LABELS = {
    "Domain-specific Terminology": "Domain-specific Terminology",
    "Domain-specific Knowledge": "Domain-specific Knowledge",
    "Expert-level Reasoning": "Expert-level Reasoning",
    "Drawing Interpretation": "Drawing Interpretation",
    "Exper-level Comprehension": "Expert-level Comprehension",
}


def _cells(row: str, tag: str) -> list[str]:
    return [
        html.unescape(re.sub(r"<[^>]+>", "", x)).strip()
        for x in re.findall(rf"<{tag}>(.*?)</{tag}>", row, re.S)
    ]


def _pct(value: str) -> float | None:
    value = value.strip()
    if not value or value == "-":
        return None
    return float(value.rstrip("%"))


def _table_after(section: str, heading_pattern: str) -> str:
    m = re.search(
        heading_pattern + r".*?<table>(.*?)</table>",
        section,
        re.S,
    )
    if not m:
        raise ValueError(f"Could not find table for {heading_pattern}")
    return m.group(1)


def _parse_table(table: str) -> tuple[list[str], dict[str, dict[str, float | None]]]:
    head_row = re.search(r"<thead>.*?<tr>(.*?)</tr>.*?</thead>", table, re.S)
    if not head_row:
        raise ValueError("Missing table header")
    headers = _cells(head_row.group(1), "th")

    body = re.search(r"<tbody>(.*?)</tbody>", table, re.S)
    if not body:
        raise ValueError("Missing table body")

    parsed: dict[str, dict[str, float | None]] = {}
    for row in re.findall(r"<tr>(.*?)</tr>", body.group(1), re.S):
        values = _cells(row, "td")
        if len(values) != len(headers):
            raise ValueError(f"Header/cell mismatch: {len(headers)} vs {len(values)}")
        model_id = values[1]
        parsed[model_id] = {
            key: _pct(value)
            for key, value in zip(headers[2:], values[2:])
        }
    return headers[2:], parsed


def build() -> Path:
    text = README.read_text(encoding="utf-8")
    subject_section = text.split("## Leaderboard (Subjects)", 1)[1].split(
        "## Leaderboard (Dimensions)", 1
    )[0]
    dimension_section = text.split("## Leaderboard (Dimensions)", 1)[1].split(
        "## Evaluation Guidelines", 1
    )[0]

    split_patterns = {
        "dev": r"### Locale: en — Split: dev",
        "test": r"### Locale: en — Split: test",
        "val": r"### Locale: en — Split: val",
        "all": r"### Locale: en — All splits \(weighted\)",
    }

    subject_tables = {}
    dimension_tables = {}
    subject_headers = dimension_headers = None

    for split, pattern in split_patterns.items():
        sh, sr = _parse_table(_table_after(subject_section, pattern))
        dh, dr = _parse_table(_table_after(dimension_section, pattern))
        subject_headers = subject_headers or sh
        dimension_headers = dimension_headers or dh
        if sh != subject_headers:
            raise ValueError(f"Subject headers changed in {split}")
        if dh != dimension_headers:
            raise ValueError(f"Dimension headers changed in {split}")
        subject_tables[split] = sr
        dimension_tables[split] = dr

    model_ids = list(subject_tables["all"].keys())
    expected = set(DISPLAY_NAMES)
    actual = set(model_ids)
    if actual != expected:
        raise ValueError(
            f"Display-name mapping mismatch; missing={sorted(actual-expected)}, "
            f"extra={sorted(expected-actual)}"
        )

    for split in split_patterns:
        if set(subject_tables[split]) != actual:
            raise ValueError(f"Subject model set mismatch in {split}")
        if set(dimension_tables[split]) != actual:
            raise ValueError(f"Dimension model set mismatch in {split}")

    subject_keys = [h for h in subject_headers if h != "Total"]
    dimension_keys = [h for h in dimension_headers if h != "Total"]

    payload = {
        "schema_version": 1,
        "subjects": [
            {"key": key, "label": SUBJECT_LABELS.get(key, key.replace("_", " "))}
            for key in subject_keys
        ],
        "dimensions": [
            {"key": key, "label": DIMENSION_LABELS.get(key, key)}
            for key in dimension_keys
        ],
        "models": [],
    }

    for model_id in model_ids:
        entry = {
            "model_id": model_id,
            "name": DISPLAY_NAMES[model_id],
            "splits": {},
        }
        for split in split_patterns:
            subjects = subject_tables[split][model_id]
            dimensions = dimension_tables[split][model_id]
            if subjects["Total"] != dimensions["Total"]:
                raise ValueError(f"Total mismatch: {model_id} {split}")
            entry["splits"][split] = {
                "total": subjects["Total"],
                "subjects": {key: subjects[key] for key in subject_keys},
                "dimensions": {key: dimensions[key] for key in dimension_keys},
            }
        payload["models"].append(entry)

    OUTPUT.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return OUTPUT


if __name__ == "__main__":
    print(build())
