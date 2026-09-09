"""Validate a completed MMCE model run against the current dataset snapshot."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

SUBJECTS = [
    "Architectural_Planning",
    "Building_System",
    "Comprehensive_Understanding",
    "Construction_Management",
    "Domain_Reasoning",
    "Drawing_Interpretation",
    "Interior",
    "Materials",
    "Safety_Management",
    "Standard_Nomenclature",
    "Structural_Engineering",
]
SPLITS = ["dev", "val", "test"]
DATASET = "pikaybh/MMCE"


def load_rows(subject: str, split: str) -> list[dict]:
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN") or None
    p = hf_hub_download(
        repo_id=DATASET,
        repo_type="dataset",
        filename=f"{subject}/{split}.parquet",
        token=token,
    )
    return pq.read_table(p).to_pylist()


def identity_matches(requested: str, actual: str) -> bool:
    return bool(actual) and (actual == requested or actual.startswith(requested + "-"))


def expected_run_keys(rows: list[dict]) -> list[str]:
    counts = Counter(str(row["id"]) for row in rows)
    keys = []
    for idx, row in enumerate(rows):
        rid = str(row["id"])
        keys.append(rid if counts[rid] == 1 else f"{rid}#row{idx}")
    return keys


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--root", default="output/mcqa/en")
    ap.add_argument("--write-manifest", action="store_true")
    args = ap.parse_args()

    root = Path(args.root) / args.model
    errors: list[str] = []
    cells = []
    total_expected = total_completed = total_correct = 0.0
    actual_models: dict[str, int] = {}
    duplicate_id_cells = {}

    for split in SPLITS:
        for subject in SUBJECTS:
            dataset_rows = load_rows(subject, split)
            dataset_ids = [str(x["id"]) for x in dataset_rows]
            expected_keys = expected_run_keys(dataset_rows)
            expected_n = len(dataset_rows)
            total_expected += expected_n
            dups = {k: v for k, v in Counter(dataset_ids).items() if v > 1}
            if dups:
                duplicate_id_cells[f"{split}/{subject}"] = dups

            cell = root / split / subject
            of = cell / "output.json"
            ef = cell / "evaluation.json"
            rf = cell / "result.json"
            pf = cell / "output.partial.json"
            if pf.exists():
                errors.append(f"{split}/{subject}: partial checkpoint remains")
            if not (of.exists() and ef.exists() and rf.exists()):
                errors.append(f"{split}/{subject}: missing output/evaluation/result")
                cells.append(
                    {"split": split, "subject": subject, "expected": expected_n, "completed": 0}
                )
                continue

            output = json.loads(of.read_text())
            evaluation = json.loads(ef.read_text())
            result = json.loads(rf.read_text())
            output_ids = [str(x.get("id")) for x in output]
            output_keys = [
                str(x.get("_mmce_run_key", x.get("id"))) for x in output
            ]

            if len(output) != expected_n:
                errors.append(
                    f"{split}/{subject}: output n={len(output)} expected={expected_n}"
                )
            if Counter(output_ids) != Counter(dataset_ids):
                errors.append(f"{split}/{subject}: output ID multiplicity mismatch")
            if output_ids != dataset_ids:
                errors.append(f"{split}/{subject}: output row order/IDs mismatch")
            if output_keys != expected_keys:
                errors.append(f"{split}/{subject}: internal run keys mismatch")
            if len(set(output_keys)) != len(output_keys):
                errors.append(f"{split}/{subject}: duplicate internal run keys")
            if list(evaluation.keys()) != expected_keys:
                errors.append(f"{split}/{subject}: evaluation keys/order mismatch")
            if int(result.get("num_example", -1)) != expected_n:
                errors.append(
                    f"{split}/{subject}: result n={result.get('num_example')} expected={expected_n}"
                )

            for row in output:
                actual = str((row.get("full_response") or {}).get("model") or "")
                actual_models[actual] = actual_models.get(actual, 0) + 1
                if not identity_matches(args.model, actual):
                    errors.append(
                        f"{split}/{subject}/{row.get('_mmce_run_key', row.get('id'))}: "
                        f"model mismatch {actual!r}"
                    )

            correct = sum(
                1 for row in output if str(row.get("judge", "")).lower() == "correct"
            )
            acc = correct / len(output) if output else 0.0
            if abs(float(result.get("acc", -1)) - acc) > 1e-12:
                errors.append(
                    f"{split}/{subject}: result acc={result.get('acc')} recomputed={acc}"
                )

            total_completed += len(output)
            total_correct += correct
            cells.append(
                {
                    "split": split,
                    "subject": subject,
                    "expected": expected_n,
                    "completed": len(output),
                    "correct": correct,
                    "accuracy": acc,
                }
            )

    complete = not errors and len(cells) == 33 and total_completed == total_expected
    manifest = {
        "dataset": DATASET,
        "requested_model": args.model,
        "actual_models": actual_models,
        "subjects_expected": 11,
        "splits_expected": 3,
        "cells_expected": 33,
        "cells_completed": sum(
            1 for x in cells if x.get("completed") == x.get("expected")
        ),
        "examples_expected": int(total_expected),
        "examples_completed": int(total_completed),
        "correct": int(total_correct),
        "accuracy": (total_correct / total_completed) if total_completed else None,
        "duplicate_id_cells": duplicate_id_cells,
        "complete": complete,
        "errors": errors,
        "cells": cells,
    }

    print(json.dumps({k: v for k, v in manifest.items() if k != "cells"}, indent=2))
    if args.write_manifest:
        root.mkdir(parents=True, exist_ok=True)
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"manifest={root/'manifest.json'}")

    if not complete:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
