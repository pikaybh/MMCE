#!/usr/bin/env python
"""
Compute tasks-based accuracy stats for Drawing_Interpretation outputs.

- Reads a model's output.json under: output/mcqa/<locale>/<model>/<split>/Drawing_Interpretation/output.json
- Joins each record with the original dataset metadata to get `tasks` label using the `id` key
  - Primary: offline Arrow fallback via LOCAL_DS_CACHE (repo-local or custom path)
  - Fallback: datasets.load_dataset("pikaybh/kocem_v2", config="Drawing_Interpretation", split)
- Aggregates micro accuracy per `tasks` and writes CSV

Usage (examples):
  uv run dev/gemini_di_tasks_stats.py \
	--root output/mcqa/en \
	--model gemini-2.5-pro \
	--split test \
	--outdir output/analysis

Env:
  LOCAL_DS_CACHE: if set, searches Arrow files under this folder for kocem_v2/Drawing_Interpretation <split>
  DS_PATH: HF dataset path (default: pikaybh/kocem_v2)
  DS_CACHE_PATH: cache dir for datasets.load_dataset
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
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
	subject: str = "Drawing_Interpretation"


def _read_output_json(path: str) -> list[dict]:
	with open(path, "r", encoding="utf-8") as f:
		data = json.load(f)
	# Expect list of records containing: id, judge, ...
	return data


def _try_load_mapping_offline(local_cache: str, subset: str, split: str) -> Dict[str, str]:
	"""
	Try to build id -> tasks mapping from local Arrow cache under LOCAL_DS_CACHE.

	Heuristics: look for files like .../<provider>___kocem_v2/<subset>/**/kocem_v2-<split>.arrow
	Read via datasets.Dataset.from_file to extract 'id' and 'tasks'.
	"""
	try:
		from datasets import Dataset  # type: ignore
	except Exception:
		return {}

	base = Path(local_cache)
	if not base.exists():
		return {}

	matches = list(base.rglob(f"*/{subset}/**/kocem_v2-{split}.arrow"))
	mapping: Dict[str, str] = {}
	for arrow_path in matches:
		try:
			ds = Dataset.from_file(str(arrow_path))
			# Some columns might be strings of JSON; ensure we just fetch strings
			id_col = ds.column_names
			if "id" not in id_col or "tasks" not in id_col:
				# Some caches might store without tasks; skip
				continue
			for row in ds:
				rid = row.get("id")
				task = row.get("tasks")
				if isinstance(rid, str) and isinstance(task, str):
					mapping[rid] = task
		except Exception:
			continue
	return mapping


def _try_load_mapping_online(ds_path: str, split: str, cache_dir: str | None) -> Dict[str, str]:
	"""
	Load id -> tasks mapping using datasets.load_dataset with config="Drawing_Interpretation".
	"""
	try:
		from datasets import load_dataset  # type: ignore
	except Exception:
		return {}

	try:
		ds = load_dataset(ds_path, "Drawing_Interpretation", split=split, cache_dir=cache_dir)
	except Exception:
		return {}

	mapping: Dict[str, str] = {}
	# Ensure columns present
	if "id" not in ds.column_names or "tasks" not in ds.column_names:
		return {}
	for row in ds:
		rid = row.get("id")
		task = row.get("tasks")
		if isinstance(rid, str) and isinstance(task, str):
			mapping[rid] = task
	return mapping


def _load_id_to_tasks(subset: str, split: str) -> Dict[str, str]:
	# 1) Offline fallback
	local_cache = os.environ.get("LOCAL_DS_CACHE")
	if local_cache:
		mapping = _try_load_mapping_offline(local_cache, subset, split)
		if mapping:
			print(f"[OK] Loaded mapping from LOCAL_DS_CACHE: {len(mapping)} ids")
			return mapping
		else:
			print("[WARN] LOCAL_DS_CACHE provided but no usable Arrow files found.")

	# 2) Online datasets
	ds_path = os.environ.get("DS_PATH", "pikaybh/kocem_v2")
	ds_cache = os.environ.get("DS_CACHE_PATH")
	mapping = _try_load_mapping_online(ds_path, split, ds_cache)
	if mapping:
		print(f"[OK] Loaded mapping from datasets: {len(mapping)} ids")
		return mapping

	print("[ERROR] Could not load id->tasks mapping from local cache or datasets.")
	return {}


def compute_stats(output_records: Iterable[dict], id_to_tasks: Dict[str, str]) -> Dict[str, Tuple[int, int]]:
	"""Return dict task -> (total, correct)."""
	counts: Dict[str, Tuple[int, int]] = defaultdict(lambda: (0, 0))
	missing = 0
	for rec in output_records:
		rid = rec.get("id")
		judge = rec.get("judge")  # "Correct" | "Wrong" | possibly other
		task = id_to_tasks.get(rid)
		if task is None:
			missing += 1
			task = "(unknown)"
		total, correct = counts[task]
		is_correct = 1 if str(judge).lower() == "correct" else 0
		counts[task] = (total + 1, correct + is_correct)
	if missing:
		print(f"[WARN] Missing tasks for {missing} ids (counted under '(unknown)')")
	return counts


def write_csv(out_path: str, model: str, split: str, counts: Dict[str, Tuple[int, int]]):
	Path(os.path.dirname(out_path)).mkdir(parents=True, exist_ok=True)
	with open(out_path, "w", newline="", encoding="utf-8") as f:
		writer = csv.writer(f)
		writer.writerow(["model", "split", "task", "total", "correct", "acc"])
		for task in sorted(counts.keys()):
			total, correct = counts[task]
			acc = (correct / total) if total else 0.0
			writer.writerow([model, split, task, total, correct, f"{acc:.6f}"])
	print(f"[OK] Wrote {out_path}")


def main(argv: list[str] | None = None) -> int:
	p = argparse.ArgumentParser(description="Compute tasks-based accuracy stats for Drawing_Interpretation outputs")
	p.add_argument("--root", default=os.path.join("output", "mcqa", "en"), help="Root output dir: output/mcqa/<locale>")
	p.add_argument("--model", default="gemini-2.5-pro", help="Model directory name under root")
	p.add_argument("--split", default="test", choices=["val", "test"], help="Data split")
	p.add_argument("--subject", default="Drawing_Interpretation", help="Subset/subject name (fixed for DI)")
	p.add_argument("--outdir", default=os.path.join("output", "analysis"), help="Directory to write CSV")
	args_ns = p.parse_args(argv)
	args = Args(root=args_ns.root, model=args_ns.model, split=args_ns.split, outdir=args_ns.outdir, subject=args_ns.subject)

	out_json = os.path.join(args.root, args.model, args.split, args.subject, "output.json")
	if not os.path.exists(out_json):
		print(f"[ERROR] output.json not found: {out_json}")
		return 2

	output_records = _read_output_json(out_json)
	id_to_tasks = _load_id_to_tasks(args.subject, args.split)
	if not id_to_tasks:
		# Proceed but expect many '(unknown)'
		print("[WARN] Proceeding without id->tasks mapping; all counted under '(unknown)'")

	counts = compute_stats(output_records, id_to_tasks)
	out_csv = os.path.join(args.outdir, "di_tasks.csv")
	write_csv(out_csv, args.model, args.split, counts)
	return 0


if __name__ == "__main__":
	raise SystemExit(main())

