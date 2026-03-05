"""
Aggregate accuracy by subfield from MMCE output.json files.

This script scans output/<prompt>/<locale>/<model>/<split>/<subject>/output.json
and computes micro-accuracy by `subfield`:

Outputs (written to --outdir, default: output/analysis):
  1) subject_subfield.csv
     - Columns: model, split, subject, subfield, n, correct, accuracy
  2) model_split_subfield.csv
     - Aggregated over subjects: model, split, subfield, n, correct, accuracy
  3) subfield_pivot.csv
     - Wide pivot (split, subfield) rows, model columns with micro-accuracy

Notes:
  - micro-accuracy per (model, split, [subject], subfield) is sum(correct)/sum(n) over samples
  - rows with empty/blank subfield are skipped by default (toggle via --include-empty)

Usage examples:
  uv run dev/gemini_reasoning_subfield.py \
    --root output/mcqa/en --outdir output/analysis --auto-splits --auto-subjects

  uv run dev/gemini_reasoning_subfield.py \
    --root output/mcqa/en --outdir output/analysis --splits test --subjects Domain_Reasoning
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


# ---------------- I/O helpers ----------------

def iter_model_dirs(root: Path) -> Iterable[Path]:
    for child in root.iterdir():
        if child.is_dir():
            yield child


def discover_splits(root: Path) -> List[str]:
    """Auto-detect splits present under any model by checking for output.json two levels deep."""
    splits = set()
    for model_dir in iter_model_dirs(root):
        for maybe_split in model_dir.iterdir():
            if not maybe_split.is_dir():
                continue
            found = False
            for subj_dir in maybe_split.iterdir():
                if subj_dir.is_dir() and (subj_dir / "output.json").is_file():
                    found = True
                    break
            if found:
                splits.add(maybe_split.name)
    return sorted(splits)


def discover_subjects(root: Path, splits: List[str]) -> List[str]:
    subjects = set()
    for model_dir in iter_model_dirs(root):
        for sp in splits:
            sdir = model_dir / sp
            if not sdir.is_dir():
                continue
            for subj_dir in sdir.iterdir():
                if subj_dir.is_dir() and (subj_dir / "output.json").is_file():
                    subjects.add(subj_dir.name)
    return sorted(subjects)


def find_output_json(model_dir: Path, split: str, subject: str) -> Path | None:
    p = model_dir / split / subject / "output.json"
    return p if p.is_file() else None


def load_records(path: Path) -> List[dict]:
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def extract_entry(record: dict) -> Tuple[str | None, str | None]:
    # Return (subfield, judge) if present/valid; else (None, None)
    try:
        subfield = record.get("subfield")
        # Some datasets might use key 'subfield' consistently; if not, try fallback
        if not isinstance(subfield, str):
            subfield = None
        judge = record.get("judge")
        if judge not in ("Correct", "Wrong"):
            return None, None
        return (subfield.strip() if isinstance(subfield, str) else None), judge
    except Exception:
        return None, None


# ---------------- Aggregation ----------------

@dataclass
class Counter:
    n: int = 0
    correct: int = 0

    def update(self, is_correct: bool):
        self.n += 1
        if is_correct:
            self.correct += 1

    @property
    def acc(self) -> float:
        return (self.correct / self.n) if self.n > 0 else float("nan")


def _load_id_to_subfield_map(subject: str, split: str) -> Dict[str, str] | None:
    """Load dataset split and return id -> subfield mapping using MMCE features.

    Uses environment variables DS_PATH and DS_CACHE_PATH, falling back to
    MMCE default repo name when DS_PATH is unset.
    """
    try:
        from datasets import load_dataset  # lazy import
        # Import feature schemas from project utilities
        from app.utils.ds import call_features
    except Exception:
        return None

    ds_path = os.getenv("DS_PATH", "pikaybh/MMCE")
    ds_cache = os.getenv("DS_CACHE_PATH", None)
    try:
        ds = load_dataset(
            path=ds_path,
            name=subject,
            split=split,
            cache_dir=ds_cache,
            verification_mode="no_checks",
            features=call_features(subject),
        )
    except Exception:
        return None

    mapping: Dict[str, str] = {}
    try:
        for row in ds:
            sid = row.get("id")
            subf = row.get("subfield")
            if isinstance(sid, str) and isinstance(subf, str):
                mapping[sid] = subf.strip()
        return mapping
    except Exception:
        return None


def analyze(
    root: Path,
    splits: List[str],
    subjects: List[str],
    include_empty: bool,
    enrich_from_dataset: bool,
    models: List[str] | None = None,
):
    """Return nested aggregates:
    agg[model][split][subject][subfield] -> Counter
    """
    agg: Dict[str, Dict[str, Dict[str, Dict[str, Counter]]]] = {}
    # Cache id->subfield maps per (split, subject)
    id2sub_cache: Dict[Tuple[str, str], Dict[str, str] | None] = {}

    for model_dir in iter_model_dirs(root):
        model = model_dir.name
        if models and model not in models:
            continue
        for split in splits:
            for subject in subjects:
                p = find_output_json(model_dir, split, subject)
                if not p:
                    continue
                recs = load_records(p)
                if not recs:
                    continue
                # Prepare id->subfield enrichment map if requested
                id2sub: Dict[str, str] | None = None
                if enrich_from_dataset:
                    key = (split, subject)
                    if key not in id2sub_cache:
                        id2sub_cache[key] = _load_id_to_subfield_map(subject, split)
                    id2sub = id2sub_cache.get(key)
                for rec in recs:
                    subf, judge = extract_entry(rec)
                    if (not subf) and id2sub:
                        sid = rec.get("id")
                        if isinstance(sid, str):
                            subf = id2sub.get(sid)
                    if not judge:
                        continue
                    if (not include_empty) and (not subf or not subf.strip()):
                        continue
                    key = subf if (subf and subf.strip()) else "(empty)"
                    agg.setdefault(model, {}).setdefault(split, {}).setdefault(subject, {})
                    ctr = agg[model][split][subject].setdefault(key, Counter())
                    ctr.update(judge == "Correct")
    return agg


# ---------------- Writers ----------------

def write_subject_subfield_csv(agg, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "split", "subject", "subfield", "n", "correct", "accuracy"])
        for model, split_map in sorted(agg.items()):
            for split, subj_map in sorted(split_map.items()):
                for subject, subf_map in sorted(subj_map.items()):
                    for subf, ctr in sorted(subf_map.items()):
                        acc = "" if ctr.n == 0 else f"{ctr.acc:.6f}"
                        w.writerow([model, split, subject, subf, ctr.n, ctr.correct, acc])


def write_model_split_subfield_csv(agg, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "split", "subfield", "n", "correct", "accuracy"])
        for model, split_map in sorted(agg.items()):
            for split, subj_map in sorted(split_map.items()):
                # accumulate across subjects for each subfield
                acc_map: Dict[str, Counter] = {}
                for _subject, subf_map in subj_map.items():
                    for subf, ctr in subf_map.items():
                        acc_map.setdefault(subf, Counter())
                        acc_map[subf].n += ctr.n
                        acc_map[subf].correct += ctr.correct
                for subf, ctr in sorted(acc_map.items()):
                    acc = "" if ctr.n == 0 else f"{ctr.acc:.6f}"
                    w.writerow([model, split, subf, ctr.n, ctr.correct, acc])


def write_subfield_pivot_csv(agg, out_path: Path) -> None:
    """Wide pivot: rows are (split, subfield), columns are models with micro accuracy."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Collect models
    models = sorted(agg.keys())
    # accumulate totals per (split, subfield, model)
    # totals[(split, subfield)][model] = (n, correct)
    totals: Dict[Tuple[str, str], Dict[str, Tuple[int, int]]] = {}
    for model, split_map in agg.items():
        for split, subj_map in split_map.items():
            # aggregate across subjects first
            acc_map: Dict[str, Counter] = {}
            for _subject, subf_map in subj_map.items():
                for subf, ctr in subf_map.items():
                    acc_map.setdefault(subf, Counter())
                    acc_map[subf].n += ctr.n
                    acc_map[subf].correct += ctr.correct
            for subf, ctr in acc_map.items():
                key = (split, subf)
                totals.setdefault(key, {})
                n, c = totals[key].get(model, (0, 0))
                totals[key][model] = (n + ctr.n, c + ctr.correct)

    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        header = ["split", "subfield"] + models
        w.writerow(header)
        for (split, subf) in sorted(totals.keys()):
            row = [split, subf]
            m_map = totals[(split, subf)]
            for m in models:
                if m not in m_map:
                    row.append("")
                    continue
                n, c = m_map[m]
                acc = (c / n) if n else float("nan")
                row.append(f"{acc:.6f}" if n else "")
            w.writerow(row)


# ---------------- CLI ----------------

def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Aggregate accuracy by subfield from output.json files.")
    p.add_argument("--root", default="output/mcqa/en", help="Root directory containing model folders (e.g., output/mcqa/en)")
    p.add_argument("--outdir", default="output/analysis", help="Directory to write output CSVs")
    p.add_argument("--splits", nargs="*", default=["dev", "val", "test"], help="Splits to include")
    p.add_argument("--subjects", nargs="*", default=None, help="Restrict to specific subjects; default auto-discovered when --auto-subjects")
    p.add_argument("--models", nargs="*", default=None, help="Restrict to specific models (folder names under root)")
    p.add_argument("--auto-splits", action="store_true", help="Auto-discover splits present across models")
    p.add_argument("--auto-subjects", action="store_true", help="Auto-discover subjects present across models/splits")
    p.add_argument("--include-empty", action="store_true", help="Include rows with empty/blank subfield as '(empty)'")
    p.add_argument("--no-enrich", dest="enrich", action="store_false", help="Disable enrichment from dataset (id->subfield)")
    p.set_defaults(enrich=True)
    return p.parse_args(argv)


def main(argv: List[str] | None = None) -> None:
    args = parse_args(argv)
    root = Path(args.root)
    outdir = Path(args.outdir)

    # determine splits
    if args.auto_splits:
        detected = discover_splits(root)
        splits = detected if detected else args.splits
        if detected:
            print(f"[INFO] Auto-detected splits: {detected}")
    else:
        splits = args.splits

    # determine subjects
    if args.auto_subjects:
        detected_subj = discover_subjects(root, splits)
        subjects = detected_subj if detected_subj else (args.subjects or [])
        if detected_subj:
            print(f"[INFO] Auto-detected subjects (n={len(detected_subj)}): {detected_subj}")
    else:
        subjects = args.subjects if args.subjects else discover_subjects(root, splits)

    models = args.models
    print(f"[INFO] Using splits: {splits}")
    print(f"[INFO] Using subjects (n={len(subjects)}): {subjects}")
    if models:
        print(f"[INFO] Restricting to models: {models}")

    agg = analyze(
        root,
        splits,
        subjects,
        include_empty=args.include_empty,
        enrich_from_dataset=args.enrich,
        models=models,
    )
    if not agg:
        print("No data found for given parameters.")
        return

    # write artifacts
    write_subject_subfield_csv(agg, outdir / "subject_subfield.csv")
    write_model_split_subfield_csv(agg, outdir / "model_split_subfield.csv")
    write_subfield_pivot_csv(agg, outdir / "subfield_pivot.csv")
    print("Done. Outputs:")
    print(" -", outdir / "subject_subfield.csv")
    print(" -", outdir / "model_split_subfield.csv")
    print(" -", outdir / "subfield_pivot.csv")


if __name__ == "__main__":  # pragma: no cover
    main()
