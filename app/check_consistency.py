from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, Tuple

# Reuse the authoritative subject list from difficulty_distribution
try:
    from app.difficulty_distribution import DOMAIN_KNOWLEDGE_SUBJECTS
except Exception:
    DOMAIN_KNOWLEDGE_SUBJECTS = [
        "Architectural_Planning",
        "Building_System",
        "Construction_Management",
        "Interior",
        "Materials",
        "Safety_Management",
        "Structural_Engineering",
    ]

SPLITS = ["dev", "test", "val"]


def load_csv_micro(analysis_dir: Path) -> Dict[Tuple[str, str], float]:
    """Read model_split_summary.csv -> {(model, split): weighted_accuracy}.
    Returns empty dict if file missing.
    """
    path = analysis_dir / "model_split_summary.csv"
    out: Dict[Tuple[str, str], float] = {}
    if not path.is_file():
        return out
    with path.open() as f:
        r = csv.DictReader(f)
        for row in r:
            try:
                model = row["model"]
                split = row["split"]
                acc = float(row["weighted_accuracy"]) if row.get("weighted_accuracy") else float("nan")
                out[(model, split)] = acc
            except Exception:
                continue
    return out


def recompute_from_results(root: Path) -> Dict[Tuple[str, str], float]:
    """Compute micro acc from result.json for Domain Knowledge subjects per (model, split)."""
    out: Dict[Tuple[str, str], float] = {}
    if not root.is_dir():
        return out
    for model_dir in root.iterdir():
        if not model_dir.is_dir():
            continue
        model = model_dir.name
        for split in SPLITS:
            total_n = 0
            total_sum = 0.0
            ok = False
            for subj in DOMAIN_KNOWLEDGE_SUBJECTS:
                res = model_dir / split / subj / "result.json"
                if not res.is_file():
                    # If any subject missing, we still continue; but mark as not fully present
                    continue
                try:
                    data = json.loads(res.read_text())
                    acc = float(data.get("acc", 0.0))
                    n = int(data.get("num_example", 0))
                    total_sum += acc * n
                    total_n += n
                    ok = True
                except Exception:
                    continue
            if ok and total_n > 0:
                out[(model, split)] = total_sum / total_n
    return out


def main():
    root = Path("output/mcqa/en")
    analysis_dir = Path("output/analysis")
    csv_micro = load_csv_micro(analysis_dir)
    res_micro = recompute_from_results(root)
    if not csv_micro:
        print("[WARN] No CSV micro found (model_split_summary.csv missing?)")
    if not res_micro:
        print("[WARN] Could not recompute from result.json (files missing?)")

    # Compare and report deltas
    print("model,split,csv_micro,res_micro,diff")
    keys = set(csv_micro.keys()) | set(res_micro.keys())
    for key in sorted(keys):
        cm = csv_micro.get(key)
        rm = res_micro.get(key)
        if cm is None or rm is None:
            print(f"{key[0]},{key[1]},{'' if cm is None else f'{cm:.6f}'},{'' if rm is None else f'{rm:.6f}'},")
            continue
        diff = cm - rm
        print(f"{key[0]},{key[1]},{cm:.6f},{rm:.6f},{diff:.6f}")


if __name__ == "__main__":
    main()
