#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
from collections import defaultdict
from typing import Dict, Any, Tuple


def iter_records(root: Path, models=None, splits=None, subjects=None):
    # output/<task>/<locale>/<model>/<split>/<subject>/output.json
    for model_dir in sorted(root.iterdir()):
        if not model_dir.is_dir():
            continue
        model = model_dir.name
        if models and model not in models:
            continue
        for split_dir in sorted(model_dir.iterdir()):
            if not split_dir.is_dir():
                continue
            split = split_dir.name
            if splits and split not in splits:
                continue
            for subj_dir in sorted(split_dir.iterdir()):
                if not subj_dir.is_dir():
                    continue
                subject = subj_dir.name
                if subjects and subject not in subjects:
                    continue
                out_path = subj_dir / "output.json"
                if not out_path.exists():
                    continue
                try:
                    data = json.loads(out_path.read_text(encoding="utf-8"))
                except Exception:
                    continue
                for rec in data:
                    yield model, split, subject, rec


def analyze(root: Path, models=None, splits=None, subjects=None):
    # key: (model, split, subject, subfield) -> [correct, total]
    agg: Dict[Tuple[str, str, str, str], list[int]] = defaultdict(lambda: [0, 0])
    for model, split, subject, rec in iter_records(root, models, splits, subjects):
        subfield = (rec.get("subfield") or "").strip() or "(empty)"
        judge = str(rec.get("judge", "")).lower()
        is_correct = 1 if judge == "correct" else 0
        key = (model, split, subject, subfield)
        agg[key][0] += is_correct
        agg[key][1] += 1
    return agg


def write_csvs(agg, outdir: Path):
    outdir.mkdir(parents=True, exist_ok=True)
    subject_csv = outdir / "subject_subfield.csv"
    with subject_csv.open("w", encoding="utf-8") as f:
        f.write("model,split,subject,subfield,total,correct,acc\n")
        for (model, split, subject, subfield), (correct, total) in sorted(agg.items()):
            acc = (correct / total) if total else 0.0
            f.write(f"{model},{split},{subject},{subfield},{total},{correct},{acc:.6f}\n")
    return subject_csv


def main():
    ap = argparse.ArgumentParser(description="Compute micro accuracy by subfield from output.jsons")
    ap.add_argument("--root", default="output/mcqa/en")
    ap.add_argument("--outdir", default="output/analysis")
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--splits", nargs="*", default=None)
    ap.add_argument("--subjects", nargs="*", default=None)
    args = ap.parse_args()

    root = Path(args.root)
    agg = analyze(root, args.models, args.splits, args.subjects)
    out = write_csvs(agg, Path(args.outdir))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
