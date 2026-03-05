"""Difficulty distribution analysis.

Primary Tasks (initial):
1. For the specified subfields (subjects) compute model accuracy bucketed by human_acc.
2. Recursively traverse model directories under a root like `output/mcqa/en` (default).
3. Produce per-bucket and per-subject outputs:
	a) difficulty_accuracy.csv  -> per (model, split, subject, human_acc_bucket) counts & accuracy
	b) subject_details.csv      -> per (model, split, subject) aggregate + JSON difficulty breakdown

Extended Tasks (added):
4. Compute per (model, split) summary statistics:
		- subject_count
		- total_n (sum over subjects)
		- total_correct (sum over subjects)
		- weighted_accuracy = total_correct / total_n
		- macro_accuracy = mean(subject_accuracy) across subjects (unweighted)
	-> model_split_summary.csv
5. Produce a pivot of subject accuracies per model (wide format) for convenience:
	-> subject_accuracy_pivot.csv (columns: split, subject, <model1>, <model2>, ...)

Assumptions / Conventions:
 - Each subject directory contains an `output.json` file which is a JSON array of records.
 - Each record contains at least: `human_acc` (float), `judge` ("Correct" | "Wrong").
 - human_acc is bucketed by rounding (default 3 decimals) to consolidate floating noise.
 - Provided subject list may contain spaces / typos; normalization handles:
		 "Safety Management" -> "Safety_Management"
		 "Structural Engineering" -> "Structural_Engineering"
		 "Constuction_Management" (typo) -> "Construction_Management"
 - Script uses only stdlib (no pandas requirement) for portability.

CLI Example:
  python -m app.difficulty_distribution \
	  --root output/mcqa/en \
	  --outdir output/analysis \
	  --subjects Architectural_Planning Building_System Constuction_Management Interior Materials "Safety Management" "Structural Engineering" \
	  --round 3

Outputs (all overwritten if they exist):
 - difficulty_accuracy.csv
 - subject_details.csv
 - model_split_summary.csv
 - subject_accuracy_pivot.csv

Limitations / Future Work:
 - Entire JSON file is loaded into memory per subject.
 - Confidence intervals (Wilson) not yet implemented.
 - Potential future: configurable bucket strategies (quantiles, fixed bin widths).
 - Ignores entries missing required keys.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Tuple
import sys
import csv


DEFAULT_SUBJECTS = [
	"Architectural_Planning",
	"Building_System",
	"Constuction_Management",  # intentional: user-specified typo handled in normalization
	"Interior",
	"Materials",
	"Safety Management",
	"Structural Engineering",
]

SUBJECT_NORMALIZATION_MAP = {
	# map normalized (lower, underscores) to canonical directory name
	"constuction_management": "Construction_Management",  # fix typo
	"construction_management": "Construction_Management",
	"safety_management": "Safety_Management",
	"structural_engineering": "Structural_Engineering",
}

# Subjects in the MMCE schema that belong to the Dimension: "Domain-specific Knowledge"
DOMAIN_KNOWLEDGE_SUBJECTS = [
	"Architectural_Planning",
	"Building_System",
	"Construction_Management",
	"Interior",
	"Materials",
	"Safety_Management",
	"Structural_Engineering",
]


def normalize_subject_input(name: str) -> str:
	"""Normalize user-specified subject into directory form."""
	key = name.strip().lower().replace(" ", "_")
	if key in SUBJECT_NORMALIZATION_MAP:
		return SUBJECT_NORMALIZATION_MAP[key]
	# Title-case segments separated by underscore to align typical directory capitalisation
	# but preserve existing capitalization if directory likely matches.
	# If user already provided with underscores and caps (e.g., Architectural_Planning) keep.
	if "_" in name and any(c.isupper() for c in name):
		return name
	# Basic heuristic: convert each segment to Title Case
	return "_".join(seg.capitalize() for seg in key.split("_"))


def collect_subjects(subject_args: List[str] | None) -> List[str]:
	subjects = subject_args if subject_args else DEFAULT_SUBJECTS
	canon = []
	for s in subjects:
		canon.append(normalize_subject_input(s))
	# Deduplicate preserving order
	seen = set()
	ordered = []
	for c in canon:
		if c not in seen:
			ordered.append(c)
			seen.add(c)
	return ordered


@dataclass
class DifficultyBucket:
	n: int = 0
	correct: int = 0

	def update(self, is_correct: bool):
		self.n += 1
		if is_correct:
			self.correct += 1

	@property
	def accuracy(self) -> float:
		if self.n == 0:
			return float("nan")
		return self.correct / self.n


@dataclass
class SubjectAggregate:
	buckets: Dict[str, DifficultyBucket] = field(default_factory=dict)
	total_n: int = 0
	total_correct: int = 0
	# categorical difficulty (e.g., Easy/Medium/Hard) -> DifficultyBucket
	difficulty_levels: Dict[str, DifficultyBucket] = field(default_factory=dict)

	def update(self, bucket_key: str, is_correct: bool):
		if bucket_key not in self.buckets:
			self.buckets[bucket_key] = DifficultyBucket()
		self.buckets[bucket_key].update(is_correct)
		self.total_n += 1
		if is_correct:
			self.total_correct += 1

	def update_difficulty(self, difficulty: str | None, is_correct: bool):
		if not difficulty:
			return
		key = difficulty.strip()
		if not key:
			return
		if key not in self.difficulty_levels:
			self.difficulty_levels[key] = DifficultyBucket()
		self.difficulty_levels[key].update(is_correct)

	@property
	def accuracy(self) -> float:
		if self.total_n == 0:
			return float("nan")
		return self.total_correct / self.total_n


def iter_model_dirs(root: Path) -> Iterable[Path]:
	for child in root.iterdir():
		if child.is_dir():
			yield child


def discover_splits(root: Path) -> List[str]:
	"""Auto-detect splits by enumerating immediate subdirectories under each model directory.

	A split is kept if at least one subject directory underneath contains an output.json file.
	"""
	splits = set()
	for model_dir in iter_model_dirs(root):
		for maybe_split in model_dir.iterdir():
			if not maybe_split.is_dir():
				continue
			# Heuristic: has at least one output.json two levels deep
			found = False
			for subj_dir in maybe_split.iterdir():
				if not subj_dir.is_dir():
					continue
				if (subj_dir / "output.json").is_file():
					found = True
					break
			if found:
				splits.add(maybe_split.name)
	return sorted(splits)


def discover_subjects(root: Path, splits: List[str]) -> List[str]:
	"""Auto-detect subjects that appear under any model / split (with output.json)."""
	subjects = set()
	for model_dir in iter_model_dirs(root):
		for split in splits:
			split_dir = model_dir / split
			if not split_dir.is_dir():
				continue
			for subj_dir in split_dir.iterdir():
				if not subj_dir.is_dir():
					continue
				if (subj_dir / "output.json").is_file():
					subjects.add(subj_dir.name)
	return sorted(subjects)


def find_subject_output_json(model_dir: Path, split: str, subject: str) -> Path | None:
	candidate = model_dir / split / subject / "output.json"
	if candidate.is_file():
		return candidate
	return None


def load_records(path: Path):
	try:
		with path.open() as f:
			data = json.load(f)
		if not isinstance(data, list):
			return []
		return data
	except Exception:
		return []


def extract_entry(record: dict) -> Tuple[float, bool, str | None] | None:
	# Accept either 'judge': 'Correct' or 'Wrong'. Some entries may omit.
	if 'human_acc' not in record or 'judge' not in record:
		return None
	try:
		human_acc = float(record['human_acc'])
	except Exception:
		return None
	judge = record['judge']
	if judge not in ("Correct", "Wrong"):
		return None
	is_correct = judge == "Correct"
	difficulty = record.get('difficulty') if isinstance(record.get('difficulty'), str) else None
	return human_acc, is_correct, difficulty


def round_bucket(value: float, ndigits: int) -> str:
	# Use quantization via format to ensure consistent string (avoid binary repr noise)
	fmt = f"{{:.{ndigits}f}}"
	return fmt.format(value)


def analyze(root: Path, subjects: List[str], splits: List[str], round_ndigits: int):
	# model -> split -> subject -> SubjectAggregate
	aggregates: Dict[str, Dict[str, Dict[str, SubjectAggregate]]] = {}

	for model_dir in iter_model_dirs(root):
		model_name = model_dir.name
		for split in splits:
			for subject in subjects:
				out_json = find_subject_output_json(model_dir, split, subject)
				if not out_json:
					continue
				records = load_records(out_json)
				if not records:
					continue
				for rec in records:
					entry = extract_entry(rec)
					if not entry:
						continue
					human_acc, is_correct, difficulty = entry
					bucket = round_bucket(human_acc, round_ndigits)
					aggregates.setdefault(model_name, {}) \
						.setdefault(split, {}) \
						.setdefault(subject, SubjectAggregate())
					agg = aggregates[model_name][split][subject]
					agg.update(bucket, is_correct)
					agg.update_difficulty(difficulty, is_correct)
	return aggregates


def write_difficulty_csv(aggregates, out_path: Path):
	out_path.parent.mkdir(parents=True, exist_ok=True)
	with out_path.open("w", newline="") as f:
		writer = csv.writer(f)
		writer.writerow(["model", "split", "subject", "human_acc_bucket", "n", "correct", "accuracy"])
		for model, split_map in sorted(aggregates.items()):
			for split, subj_map in sorted(split_map.items()):
				for subject, agg in sorted(subj_map.items()):
					for bucket_key, bucket in sorted(agg.buckets.items(), key=lambda kv: float(kv[0])):
						writer.writerow([
							model,
							split,
							subject,
							bucket_key,
							bucket.n,
							bucket.correct,
							f"{bucket.accuracy:.6f}",
						])


def write_subject_detail_csv(aggregates, out_path: Path):
	out_path.parent.mkdir(parents=True, exist_ok=True)
	with out_path.open("w", newline="") as f:
		writer = csv.writer(f)
		writer.writerow([
			"model",
			"split",
			"subject",
			"total_n",
			"total_correct",
			"accuracy",
			"difficulty_breakdown_json",
		])
		for model, split_map in sorted(aggregates.items()):
			for split, subj_map in sorted(split_map.items()):
				for subject, agg in sorted(subj_map.items()):
					breakdown = {
						bucket_key: {
							"n": b.n,
							"correct": b.correct,
							"acc": round(b.accuracy, 6),
						}
						for bucket_key, b in sorted(agg.buckets.items(), key=lambda kv: float(kv[0]))
					}
					writer.writerow([
						model,
						split,
						subject,
						agg.total_n,
						agg.total_correct,
						f"{agg.accuracy:.6f}",
						json.dumps(breakdown, ensure_ascii=False),
					])


def write_subject_difficulty_csv(aggregates, out_path: Path):
	"""Per (model, split, subject, difficulty) counts & accuracy."""
	out_path.parent.mkdir(parents=True, exist_ok=True)
	with out_path.open("w", newline="") as f:
		writer = csv.writer(f)
		writer.writerow(["model", "split", "subject", "difficulty", "n", "correct", "accuracy"])
		for model, split_map in sorted(aggregates.items()):
			for split, subj_map in sorted(split_map.items()):
				for subject, agg in sorted(subj_map.items()):
					for diff, bucket in sorted(agg.difficulty_levels.items()):
						writer.writerow([
							model,
							split,
							subject,
							diff,
							bucket.n,
							bucket.correct,
							f"{bucket.accuracy:.6f}",
						])


def write_model_split_difficulty_csv(aggregates, out_path: Path):
	"""Aggregate (model, split, difficulty) over all subjects."""
	out_path.parent.mkdir(parents=True, exist_ok=True)
	with out_path.open("w", newline="") as f:
		writer = csv.writer(f)
		writer.writerow(["model", "split", "difficulty", "n", "correct", "accuracy"])
		for model, split_map in sorted(aggregates.items()):
			for split, subj_map in sorted(split_map.items()):
				# difficulty -> DifficultyBucket aggregate
				agg_map: Dict[str, DifficultyBucket] = {}
				for subject, agg in subj_map.items():
					for diff, bucket in agg.difficulty_levels.items():
						if diff not in agg_map:
							agg_map[diff] = DifficultyBucket()
						agg_map[diff].n += bucket.n
						agg_map[diff].correct += bucket.correct
				for diff, bucket in sorted(agg_map.items()):
					acc = bucket.accuracy if bucket.n else float('nan')
					writer.writerow([
						model,
						split,
						diff,
						bucket.n,
						bucket.correct,
						f"{acc:.6f}" if bucket.n else "",
					])


def write_difficulty_pivot_csv(aggregates, out_path: Path):
	"""Wide pivot: (split, difficulty) rows with model accuracies aggregated over all subjects (micro = weighted by n)."""
	out_path.parent.mkdir(parents=True, exist_ok=True)
	models = sorted(aggregates.keys())
	# key = (split, difficulty) -> model -> (n, correct)
	accumulator: Dict[Tuple[str, str], Dict[str, Tuple[int, int]]] = {}
	for model, split_map in aggregates.items():
		for split, subj_map in split_map.items():
			for subject, agg in subj_map.items():
				for diff, bucket in agg.difficulty_levels.items():
					key = (split, diff)
					accumulator.setdefault(key, {})
					n, c = accumulator[key].get(model, (0, 0))
					accumulator[key][model] = (n + bucket.n, c + bucket.correct)

	with out_path.open("w", newline="") as f:
		writer = csv.writer(f)
		header = ["split", "difficulty"] + models
		writer.writerow(header)
		for (split, diff) in sorted(accumulator.keys()):
			row = [split, diff]
			model_map = accumulator[(split, diff)]
			for m in models:
				if m not in model_map:
					row.append("")
					continue
				n, c = model_map[m]
				acc = c / n if n else float('nan')
				row.append(f"{acc:.6f}" if n else "")
			writer.writerow(row)


def _collect_all_difficulties(aggregates) -> List[str]:
	labels = set()
	for model, split_map in aggregates.items():
		for split, subj_map in split_map.items():
			for subject, agg in subj_map.items():
				labels.update(agg.difficulty_levels.keys())
	# Preferred canonical ordering if present
	preferred = ["Easy", "Medium", "Hard"]
	ordered = [d for d in preferred if d in labels]
	# Append any remaining labels alphabetically
	ordered.extend(sorted(d for d in labels if d not in ordered))
	return ordered


def write_subject_difficulty_wide_csv(aggregates, out_path: Path):
	"""Wide format per (model, split, subject) with difficulty columns.

	Columns: model, split, subject, total_n, total_correct, accuracy,
	then for each difficulty label: <diff>_n, <diff>_correct, <diff>_acc
	"""
	out_path.parent.mkdir(parents=True, exist_ok=True)
	labels = _collect_all_difficulties(aggregates)
	with out_path.open("w", newline="") as f:
		writer = csv.writer(f)
		header = [
			"model", "split", "subject", "total_n", "total_correct", "accuracy"
		]
		for d in labels:
			header.extend([f"{d}_n", f"{d}_correct", f"{d}_acc"])
		writer.writerow(header)
		for model, split_map in sorted(aggregates.items()):
			for split, subj_map in sorted(split_map.items()):
				for subject, agg in sorted(subj_map.items()):
					row = [
						model,
						split,
						subject,
						agg.total_n,
						agg.total_correct,
						f"{agg.accuracy:.6f}" if agg.total_n else "",
					]
					for d in labels:
						bucket = agg.difficulty_levels.get(d)
						if not bucket or bucket.n == 0:
							row.extend(["", "", ""])
						else:
							row.extend([bucket.n, bucket.correct, f"{bucket.accuracy:.6f}"])
					writer.writerow(row)


def write_model_split_difficulty_wide_csv(aggregates, out_path: Path):
	"""Wide format aggregated over subjects per (model, split).

	Columns: model, split, total_n, total_correct, weighted_accuracy,
	then per difficulty: <diff>_n, <diff>_correct, <diff>_acc
	"""
	out_path.parent.mkdir(parents=True, exist_ok=True)
	labels = _collect_all_difficulties(aggregates)
	with out_path.open("w", newline="") as f:
		writer = csv.writer(f)
		header = ["model", "split", "total_n", "total_correct", "weighted_accuracy"]
		for d in labels:
			header.extend([f"{d}_n", f"{d}_correct", f"{d}_acc"])
		writer.writerow(header)
		for model, split_map in sorted(aggregates.items()):
			for split, subj_map in sorted(split_map.items()):
				# aggregate totals
				total_n = 0
				total_correct = 0
				# difficulty aggregators
				diff_map: Dict[str, DifficultyBucket] = {d: DifficultyBucket() for d in labels}
				for subject, agg in subj_map.items():
					total_n += agg.total_n
					total_correct += agg.total_correct
					for d, bucket in agg.difficulty_levels.items():
						if d not in diff_map:
							diff_map[d] = DifficultyBucket()
						diff_map[d].n += bucket.n
						diff_map[d].correct += bucket.correct
				if total_n == 0:
					continue
				weighted_acc = total_correct / total_n if total_n else float('nan')
				row = [
					model, split, total_n, total_correct,
					f"{weighted_acc:.6f}" if total_n else "",
				]
				for d in labels:
					bucket = diff_map.get(d)
					if not bucket or bucket.n == 0:
						row.extend(["", "", ""])
					else:
						row.extend([bucket.n, bucket.correct, f"{bucket.accuracy:.6f}"])
				writer.writerow(row)


def write_model_split_summary_csv(aggregates, out_path: Path):
	"""Summarize each (model, split) across all subjects.

	weighted_accuracy: total_correct / total_n (micro)
	macro_accuracy: mean of per-subject accuracies (subjects with total_n>0)
	"""
	out_path.parent.mkdir(parents=True, exist_ok=True)
	with out_path.open("w", newline="") as f:
		writer = csv.writer(f)
		writer.writerow([
			"model",
			"split",
			"subject_count",
			"total_n",
			"total_correct",
			"weighted_accuracy",
			"macro_accuracy",
		])
		for model, split_map in sorted(aggregates.items()):
			for split, subj_map in sorted(split_map.items()):
				subject_accs = []
				total_n = 0
				total_correct = 0
				for subject, agg in subj_map.items():
					if agg.total_n > 0:
						subject_accs.append(agg.accuracy)
						total_n += agg.total_n
						total_correct += agg.total_correct
				if not subject_accs or total_n == 0:
					continue
				weighted_accuracy = total_correct / total_n
				macro_accuracy = sum(subject_accs) / len(subject_accs)
				writer.writerow([
					model,
					split,
					len(subject_accs),
					total_n,
					total_correct,
					f"{weighted_accuracy:.6f}",
					f"{macro_accuracy:.6f}",
				])


def write_subject_accuracy_pivot_csv(aggregates, out_path: Path):
	"""Create a wide pivot: (split, subject) rows with one column per model accuracy.

	Missing (model, split, subject) combinations are left blank.
	"""
	out_path.parent.mkdir(parents=True, exist_ok=True)
	# Collect all models and all (split, subject) pairs
	models = sorted(aggregates.keys())
	rows = {}  # (split, subject) -> {model: accuracy}
	for model, split_map in aggregates.items():
		for split, subj_map in split_map.items():
			for subject, agg in subj_map.items():
				key = (split, subject)
				rows.setdefault(key, {})[model] = agg.accuracy if agg.total_n > 0 else float('nan')

	with out_path.open("w", newline="") as f:
		writer = csv.writer(f)
		header = ["split", "subject"] + models
		writer.writerow(header)
		for (split, subject) in sorted(rows.keys()):
			model_accs = []
			model_map = rows[(split, subject)]
			for m in models:
				val = model_map.get(m)
				if val is None or (isinstance(val, float) and math.isnan(val)):
					model_accs.append("")
				else:
					model_accs.append(f"{val:.6f}")
			writer.writerow([split, subject] + model_accs)


def parse_args(argv: List[str]) -> argparse.Namespace:
	p = argparse.ArgumentParser(description="Compute accuracy by human_acc buckets across models and subjects.")
	p.add_argument("--root", default="output/mcqa/en", help="Root directory containing model folders (e.g., output/mcqa/en)")
	p.add_argument("--outdir", default="output/analysis", help="Directory to write output CSVs")
	p.add_argument("--subjects", nargs="*", default=None, help="Explicit subject names (accepts spaces, will normalize)")
	p.add_argument("--splits", nargs="*", default=["dev", "val", "test"], help="Splits to include")
	p.add_argument("--auto-subjects", action="store_true", help="Ignore --subjects and auto-discover all subjects present under any model/split")
	p.add_argument("--auto-splits", action="store_true", help="Ignore --splits and auto-discover all splits present across models")
	p.add_argument("--subject-scope", choices=["domain-knowledge", "all"], default="domain-knowledge",
				   help="Filter subjects to a specific scope. Default: domain-knowledge (Architectural_Planning, Building_System, Construction_Management, Interior, Materials, Safety_Management, Structural_Engineering). Use 'all' to include every discovered/provided subject.")
	p.add_argument("--round", type=int, default=3, help="Decimal places to round human_acc for bucket grouping")
	return p.parse_args(argv)


def main(argv: List[str] | None = None):
	args = parse_args(argv or sys.argv[1:])
	root = Path(args.root)
	outdir = Path(args.outdir)

	# Determine splits
	if args.auto_splits:
		detected_splits = discover_splits(root)
		if not detected_splits:
			print("[WARN] No splits auto-detected. Check directory structure.")
			splits = args.splits  # fallback to provided defaults
		else:
			print(f"[INFO] Auto-detected splits: {detected_splits}")
			splits = detected_splits
	else:
		splits = args.splits

	# Determine subjects
	if args.auto_subjects:
		detected_subjects = discover_subjects(root, splits)
		if not detected_subjects:
			print("[WARN] No subjects auto-detected. Using defaults.")
			subjects = collect_subjects(None)
		else:
			print(f"[INFO] Auto-detected subjects (n={len(detected_subjects)}): {detected_subjects}")
			subjects = detected_subjects
	else:
		subjects = collect_subjects(args.subjects)

	# Apply subject scope filter (default: domain-knowledge)
	if args.subject_scope == "domain-knowledge":
		scope_set = set(DOMAIN_KNOWLEDGE_SUBJECTS)
		before = list(subjects)
		subjects = [s for s in subjects if s in scope_set]
		dropped = [s for s in before if s not in scope_set]
		print(f"[INFO] Subject scope: domain-knowledge -> keeping {len(subjects)} subjects; dropped {len(dropped)}: {dropped}")
	else:
		print("[INFO] Subject scope: all (no filtering)")

	print(f"[INFO] Using splits: {splits}")
	print(f"[INFO] Using subjects (n={len(subjects)}): {subjects}")

	aggregates = analyze(root, subjects, splits, args.round)
	if not aggregates:
		print("No data found for given parameters.")
		return

	# Diagnostics: summarize per split
	split_stats = {}  # split -> {models:set, subjects:set, total_n:int, total_correct:int}
	for model, split_map in aggregates.items():
		for split, subj_map in split_map.items():
			entry = split_stats.setdefault(split, {"models": set(), "subjects": set(), "total_n": 0, "total_correct": 0})
			entry["models"].add(model)
			for subject, agg in subj_map.items():
				if agg.total_n > 0:
					entry["subjects"].add(subject)
					entry["total_n"] += agg.total_n
					entry["total_correct"] += agg.total_correct
	if split_stats:
		print("[INFO] Split diagnostics:")
		for split in sorted(split_stats.keys()):
			st = split_stats[split]
			acc = st["total_correct"] / st["total_n"] if st["total_n"] else float('nan')
			print(f"  - {split}: models={len(st['models'])} subjects={len(st['subjects'])} total_n={st['total_n']} acc={acc:.4f}")
	# Warn for requested splits with zero data
	for req in splits:
		if req not in split_stats:
			print(f"[WARN] Requested split '{req}' produced no rows. (No matching output.json files?)")
	write_difficulty_csv(aggregates, outdir / "difficulty_accuracy.csv")
	write_subject_detail_csv(aggregates, outdir / "subject_details.csv")
	write_subject_difficulty_csv(aggregates, outdir / "subject_difficulty.csv")
	write_model_split_difficulty_csv(aggregates, outdir / "model_split_difficulty.csv")
	write_difficulty_pivot_csv(aggregates, outdir / "difficulty_pivot.csv")
	write_model_split_summary_csv(aggregates, outdir / "model_split_summary.csv")
	write_subject_accuracy_pivot_csv(aggregates, outdir / "subject_accuracy_pivot.csv")
	# Wide difficulty formats
	write_subject_difficulty_wide_csv(aggregates, outdir / "subject_difficulty_wide.csv")
	write_model_split_difficulty_wide_csv(aggregates, outdir / "model_split_difficulty_wide.csv")
	print("Done. Outputs:")
	print(" -", outdir / "difficulty_accuracy.csv")
	print(" -", outdir / "subject_details.csv")
	print(" -", outdir / "subject_difficulty.csv")
	print(" -", outdir / "model_split_difficulty.csv")
	print(" -", outdir / "difficulty_pivot.csv")
	print(" -", outdir / "model_split_summary.csv")
	print(" -", outdir / "subject_accuracy_pivot.csv")
	print(" -", outdir / "subject_difficulty_wide.csv")
	print(" -", outdir / "model_split_difficulty_wide.csv")


if __name__ == "__main__":  # pragma: no cover
	main()

