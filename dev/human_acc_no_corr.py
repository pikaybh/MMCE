"""Utility to plot density distributions of human accuracy and model perplexity.

Generates:
 1. Overlaid KDE (or histogram) of human_acc and log10(perplexity) on twin axes.
 2. Separate facet (subplots) comparison (human_acc vs log10(perplexity)).

Usage (after activating project venv):
  python -m dev.human_acc_no_corr \
	  --csv output/dev/gemini-2.5-pro/test/Architectural_Planning/perplexity_perplexity.csv \
	  --out plots/human_acc_perplexity

Notes:
 - Perplexity values that are inf or <=0 are filtered out.
 - log10(perplexity) is used for smoother scaling; optionally switch to ln with --log-base e.
 - If seaborn is available it will use KDE; else falls back to matplotlib hist.
 - Saves PNG + CSV summary stats.
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import matplotlib.pyplot as plt

try:
	import seaborn as sns  # type: ignore
	_HAS_SNS = True
except Exception:  # pragma: no cover
	_HAS_SNS = False


@dataclass
class Record:
	human_acc: float
	perplexity: float  # may be inf


def load(csv_path: Path) -> List[Record]:
	records: List[Record] = []
	with csv_path.open() as f:
		reader = csv.DictReader(f)
		for row in reader:
			try:
				human_acc = float(row["human_acc"])
				p_raw = row.get("perplexity", "")
				if p_raw == "inf":
					perplexity = math.inf
				else:
					perplexity = float(p_raw)
				records.append(Record(human_acc=human_acc, perplexity=perplexity))
			except Exception:
				continue
	return records


def summarize(records: List[Record]):
	human_vals = [r.human_acc for r in records]
	finite_perp = [r.perplexity for r in records if math.isfinite(r.perplexity) and r.perplexity > 0]
	return {
		"n": len(records),
		"human_mean": statistics.fmean(human_vals) if human_vals else float("nan"),
		"human_median": statistics.median(human_vals) if human_vals else float("nan"),
		"perp_count_finite": len(finite_perp),
		"perp_mean_log10": (statistics.fmean([math.log10(p) for p in finite_perp]) if finite_perp else float("nan")),
	}


def plot_density(records: List[Record], out_prefix: Path, log_base: str = "10", bins: int = 40):
	out_prefix.parent.mkdir(parents=True, exist_ok=True)
	human_vals = [r.human_acc for r in records]
	finite_perp = [r.perplexity for r in records if math.isfinite(r.perplexity) and r.perplexity > 0]
	if not finite_perp:
		raise ValueError("No finite perplexity values to plot.")

	if log_base.lower() in ("10", "log10"):
		perp_trans = [math.log10(p) for p in finite_perp]
		perp_label = "log10(perplexity)"
	elif log_base.lower() in ("e", "ln", "log"):
		perp_trans = [math.log(p) for p in finite_perp]
		perp_label = "ln(perplexity)"
	else:
		raise ValueError(f"Unsupported log_base: {log_base}")

	# 1. Overlaid densities using twin axes to preserve original human_acc scale
	fig, ax1 = plt.subplots(figsize=(8, 5))
	color_h = "tab:blue"
	color_p = "tab:red"
	if _HAS_SNS:
		sns.kdeplot(human_vals, ax=ax1, color=color_h, fill=True, alpha=0.3, label="human_acc KDE")
	else:  # fallback
		ax1.hist(human_vals, bins=bins, color=color_h, alpha=0.35, density=True, label="human_acc hist")
	ax1.set_xlabel("human_acc")
	ax1.set_ylabel("Density (human_acc)", color=color_h)
	ax1.tick_params(axis="y", labelcolor=color_h)

	ax2 = ax1.twinx()
	if _HAS_SNS:
		sns.kdeplot(perp_trans, ax=ax2, color=color_p, fill=True, alpha=0.25, label=perp_label + " KDE")
	else:
		ax2.hist(perp_trans, bins=bins, color=color_p, alpha=0.3, density=True, label=perp_label + " hist")
	ax2.set_ylabel(f"Density ({perp_label})", color=color_p)
	ax2.tick_params(axis="y", labelcolor=color_p)
	ax1.set_title("Human Accuracy vs Perplexity (log-scale transformed) Density")

	# Build combined legend
	handles1, labels1 = ax1.get_legend_handles_labels()
	handles2, labels2 = ax2.get_legend_handles_labels()
	ax1.legend(handles1 + handles2, labels1 + labels2, loc="upper center", ncol=2, frameon=False)
	fig.tight_layout()
	fig.savefig(out_prefix.with_suffix(".overlay.png"), dpi=150)

	# 2. Separate subplots for direct comparison (same density scaling per axis internally)
	fig2, axes = plt.subplots(1, 2, figsize=(11, 4))
	if _HAS_SNS:
		sns.kdeplot(human_vals, ax=axes[0], color=color_h, fill=True, alpha=0.35)
	else:
		axes[0].hist(human_vals, bins=bins, color=color_h, alpha=0.4, density=True)
	axes[0].set_title("human_acc density")
	axes[0].set_xlabel("human_acc")

	if _HAS_SNS:
		sns.kdeplot(perp_trans, ax=axes[1], color=color_p, fill=True, alpha=0.35)
	else:
		axes[1].hist(perp_trans, bins=bins, color=color_p, alpha=0.4, density=True)
	axes[1].set_title(perp_label + " density")
	axes[1].set_xlabel(perp_label)

	fig2.suptitle("Separate Densities: Human Accuracy vs Transformed Perplexity")
	fig2.tight_layout()
	fig2.savefig(out_prefix.with_suffix(".facets.png"), dpi=150)

	# 3. Save summary stats
	summary = summarize(records)
	stats_path = out_prefix.with_suffix(".summary.csv")
	with stats_path.open("w") as f:
		f.write("metric,value\n")
		for k, v in summary.items():
			f.write(f"{k},{v}\n")

	return summary


def parse_args():
	ap = argparse.ArgumentParser()
	ap.add_argument("--csv", required=True, help="Path to perplexity_perplexity.csv")
	ap.add_argument("--out", required=True, help="Output file prefix (without extension)")
	ap.add_argument("--log-base", default="10", help="log base for perplexity transform: 10|e")
	ap.add_argument("--bins", type=int, default=40, help="Histogram bins if seaborn absent")
	return ap.parse_args()


def main():
	args = parse_args()
	csv_path = Path(args.csv)
	out_prefix = Path(args.out)
	records = load(csv_path)
	if not records:
		raise SystemExit("No records loaded.")
	summary = plot_density(records, out_prefix, log_base=args.log_base, bins=args.bins)
	print("Saved plots:")
	print(" -", out_prefix.with_suffix(".overlay.png"))
	print(" -", out_prefix.with_suffix(".facets.png"))
	print("Summary stats:", summary)


if __name__ == "__main__":  # pragma: no cover
	main()

