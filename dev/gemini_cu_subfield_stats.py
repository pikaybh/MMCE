#!/usr/bin/env python
"""
Compute subfield-based accuracy stats for Comprehensive_Understanding outputs.

- Reads model outputs: output/mcqa/<locale>/<model>/<split>/Comprehensive_Understanding/output.json
- Gets each sample's subfield from either:
  1) The output.json itself (if already present via backfill or inference)
  2) id->subfield mapping from original dataset
	 - Offline: LOCAL_DS_CACHE Arrow files (no network)
	 - Online: datasets.load_dataset("pikaybh/kocem_v2", "Comprehensive_Understanding", split)
- Aggregates micro accuracy per subfield and emits a CSV.

Usage:
  uv run dev/gemini_cu_subfield_stats.py \
	--root output/mcqa/en \
	--model gemini-2.5-pro \
	--split test \
	--outdir output/analysis

Env:
  LOCAL_DS_CACHE: path to local Arrow cache
  DS_PATH: HF dataset path (default: pikaybh/kocem_v2)
  DS_CACHE_PATH: cache dir for datasets.load_dataset
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Tuple


@dataclass
class Args:
	root: str
	model: str
	split: str
	outdir: str
	locale: str = "en"
	subject: str = "Comprehensive_Understanding"


def _read_output_json(path: str) -> list[dict]:
	with open(path, "r", encoding="utf-8") as f:
		return json.load(f)


def _try_load_mapping_offline(local_cache: str, subset: str, split: str) -> Dict[str, str]:
	"""Search LOCAL_DS_CACHE for Arrow files and build id->subfield mapping."""
	try:
		from datasets import Dataset  # type: ignore
	except Exception:
		return {}
	base = Path(local_cache)
	if not base.exists():
		return {}
	mapping: Dict[str, str] = {}
	matches = list(base.rglob(f"*/{subset}/**/kocem_v2-{split}.arrow"))
	for arrow_path in matches:
		try:
			ds = Dataset.from_file(str(arrow_path))
			if "id" not in ds.column_names or "subfield" not in ds.column_names:
				continue
			for row in ds:
				rid = row.get("id")
				sub = row.get("subfield")
				if isinstance(rid, str) and isinstance(sub, str):
					mapping[rid] = sub
		except Exception:
			continue
	return mapping


def _try_load_mapping_online(ds_path: str, split: str, cache_dir: str | None) -> Dict[str, str]:
	try:
		from datasets import load_dataset  # type: ignore
	except Exception:
		return {}
	try:
		ds = load_dataset(ds_path, "Comprehensive_Understanding", split=split, cache_dir=cache_dir)
	except Exception:
		return {}
	if "id" not in ds.column_names or "subfield" not in ds.column_names:
		return {}
	mapping: Dict[str, str] = {}
	for row in ds:
		rid = row.get("id")
		sub = row.get("subfield")
		if isinstance(rid, str) and isinstance(sub, str):
			mapping[rid] = sub
	return mapping


def _load_id_to_subfield(subset: str, split: str) -> Dict[str, str]:
	local_cache = os.environ.get("LOCAL_DS_CACHE")
	if local_cache:
		mapping = _try_load_mapping_offline(local_cache, subset, split)
		if mapping:
			print(f"[OK] Loaded id->subfield from LOCAL_DS_CACHE: {len(mapping)} ids")
			return mapping
		else:
			print("[WARN] LOCAL_DS_CACHE set but no usable Arrow files found for mapping.")
	ds_path = os.environ.get("DS_PATH", "pikaybh/kocem_v2")
	ds_cache = os.environ.get("DS_CACHE_PATH")
	mapping = _try_load_mapping_online(ds_path, split, ds_cache)
	if mapping:
		print(f"[OK] Loaded id->subfield from datasets: {len(mapping)} ids")
		return mapping
	print("[ERROR] Could not load id->subfield mapping from local cache or datasets.")
	return {}


def compute_stats(output_records: Iterable[dict], id_to_sub: Dict[str, str]) -> Dict[str, Tuple[int, int]]:
	counts: Dict[str, Tuple[int, int]] = defaultdict(lambda: (0, 0))
	missing = 0
	for rec in output_records:
		rid = rec.get("id")
		judge = rec.get("judge")
		# Prefer subfield from record if present
		sub = rec.get("subfield")
		if not isinstance(sub, str) or not sub:
			sub = id_to_sub.get(rid)
		if not isinstance(sub, str) or not sub:
			sub = "(unknown)"
			missing += 1
		total, correct = counts[sub]
		is_correct = 1 if str(judge).lower() == "correct" else 0
		counts[sub] = (total + 1, correct + is_correct)
	if missing:
		print(f"[WARN] Missing subfield for {missing} ids (counted under '(unknown)')")
	return counts


def write_csv(out_path: str, model: str, split: str, counts: Dict[str, Tuple[int, int]]):
	Path(os.path.dirname(out_path)).mkdir(parents=True, exist_ok=True)
	with open(out_path, "w", newline="", encoding="utf-8") as f:
		w = csv.writer(f)
		w.writerow(["model", "split", "subfield", "total", "correct", "acc"])
		for sub in sorted(counts.keys()):
			total, correct = counts[sub]
			acc = (correct / total) if total else 0.0
			w.writerow([model, split, sub, total, correct, f"{acc:.6f}"])
	print(f"[OK] Wrote {out_path}")


def main(argv: list[str] | None = None) -> int:
	p = argparse.ArgumentParser(description="Compute subfield-based accuracy for Comprehensive_Understanding")
	p.add_argument("--root", default=os.path.join("output", "mcqa", "en"), help="Root: output/mcqa/<locale>")
	p.add_argument("--model", default="gemini-2.5-pro", help="Model dir under root")
	p.add_argument("--split", default="test", choices=["val", "test"], help="Split to analyze")
	p.add_argument("--subject", default="Comprehensive_Understanding", help="Subject folder name")
	p.add_argument("--outdir", default=os.path.join("output", "analysis"), help="Output directory for CSV")
	args_ns = p.parse_args(argv)
	args = Args(root=args_ns.root, model=args_ns.model, split=args_ns.split, outdir=args_ns.outdir, subject=args_ns.subject)

	out_json = os.path.join(args.root, args.model, args.split, args.subject, "output.json")
	if not os.path.exists(out_json):
		print(f"[ERROR] output.json not found: {out_json}")
		return 2

	output_records = _read_output_json(out_json)
	id_to_sub = _load_id_to_subfield(args.subject, args.split)
	if not id_to_sub:
		print("[WARN] Proceeding without id->subfield mapping; relying on output.json only.")

	counts = compute_stats(output_records, id_to_sub)
	out_csv = os.path.join(args.outdir, "cu_subfield.csv")
	write_csv(out_csv, args.model, args.split, counts)
	return 0


if __name__ == "__main__":
	raise SystemExit(main())

