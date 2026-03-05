#!/usr/bin/env python3
"""Fire CLI to compute & plot perplexity/avg_logprob for MMCE outputs.

Usage example:
  uv run python dev/plot_perplexity.py plot \
	  --model gpt-4.1 --locale en --splits '["dev","test"]' \
	  --subjects '["Architectural_Planning","Materials"]' \
	  --prompt mcqa --metric perplexity

Outputs saved under:
  output/dev/<model>/<split>/<subject>/perplexity_{metric}.png
  output/dev/<model>/<split>/<subject>/perplexity_{metric}.csv

If multiple subjects provided, also aggregates into:
  output/dev/<model>/<split>/ALL/...

Metric selection:
  - perplexity: exp(-avg_logprob)
  - avg_logprob: direct

Outlier / scaling controls kept minimal vs original dev script; can be extended.
"""
from __future__ import annotations

import os, json, math, csv, ast
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CANONICAL_PATTERNS = [
	"full_response.response_metadata.avg_logprobs",
	"full_response.response_metadata.avg_logprob",
	"avg_logprobs",
	"avg_logprob",
	"mean_logprob",
]

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = Path(os.getenv("OUTPUT_PATH", REPO_ROOT / "output"))


def _get_nested(d: Dict[str, Any], dotted: str) -> Any:
	cur: Any = d
	for part in dotted.split("."):
		if not isinstance(cur, dict) or part not in cur:
			return None
		cur = cur[part]
	return cur


def _find_avg_logprob(item: Dict[str, Any], forced_key: Optional[str] = None) -> Tuple[Optional[float], Optional[str]]:
	if forced_key:
		val = _get_nested(item, forced_key)
		if val is not None:
			try:
				return float(val), forced_key
			except Exception:
				return None, forced_key
	for k in CANONICAL_PATTERNS:
		val = _get_nested(item, k)
		if val is not None:
			try:
				return float(val), k
			except Exception:
				return None, k
	return None, None


def _extract_is_correct(item: Dict[str, Any]) -> Optional[bool]:
	for k in ("is_correct","correct","model_correct","pred_correct"):
		if k in item:
			v = item[k]
			if isinstance(v, bool):
				return v
			s = str(v).strip().lower()
			if s in ("true","1","yes"): return True
			if s in ("false","0","no"): return False
	j = item.get("judge")
	if isinstance(j, str):
		s = j.strip().lower()
		if s == "correct": return True
		if s == "wrong": return False
	return None


def _discover_output_jsons(prompt: str, locale: str, model: str, splits: List[str], subjects: List[str]) -> Dict[Tuple[str,str], Path]:
	"""Return mapping (split, subject) -> output.json path if exists."""
	base = OUTPUT_ROOT / prompt / locale / model
	mapping: Dict[Tuple[str,str], Path] = {}
	for split in splits:
		for subj in subjects:
			cand = base / split / subj / "output.json"
			if cand.is_file():
				mapping[(split, subj)] = cand
	return mapping


def _load_output_list(path: Path) -> List[Dict[str, Any]]:
	with path.open("r", encoding="utf-8") as f:
		data = json.load(f)
	if not isinstance(data, list):
		raise ValueError(f"output.json not list: {path}")
	return data


def _process_records(records: List[Dict[str, Any]], metric: str, avg_key: Optional[str]) -> pd.DataFrame:
	rows: List[Dict[str, Any]] = []
	for item in records:
		_id = item.get("id")
		try:
			human_acc = float(item.get("human_acc", float("nan")))
		except Exception:
			human_acc = float("nan")
		avg_lp, _ = _find_avg_logprob(item, forced_key=avg_key)
		if avg_lp is None:
			ppl = float("nan")
		else:
			try:
				ppl = math.exp(-avg_lp)
			except OverflowError:
				ppl = float("inf")
		is_corr = _extract_is_correct(item)
		rows.append({
			"id": _id,
			"human_acc": human_acc,
			"avg_logprob": avg_lp if avg_lp is not None else float("nan"),
			"perplexity": ppl,
			"is_correct": bool(is_corr) if is_corr is not None else False,
		})
	df = pd.DataFrame(rows)
	df.sort_values(by=["human_acc"], inplace=True, na_position="last")
	# choose metric column existing fallback
	if metric == "perplexity":
		# ensure some finite positive
		mask = np.isfinite(df["perplexity"]) & (df["perplexity"] > 0)
		if not mask.any():
			metric = "avg_logprob"
	if metric == "avg_logprob":
		mask = np.isfinite(df["avg_logprob"])
		if not mask.any():
			raise ValueError("No plottable values for avg_logprob")
	df["_metric"] = df[metric]
	df.attrs["metric_name"] = metric
	return df


def _plot(
	df: pd.DataFrame,
	title: str,
	out_png: Path,
	yscale: str = "linear",
	ymax_pctl: float | None = None,
	stats_annot: str = "",
	max_metric: float | None = None,
	auto_cap_percentile: float | None = 99.9,
	show_raw_means: bool = False,
):
	metric = df.attrs.get("metric_name", "perplexity")
	plt.figure(figsize=(10,6))

	# Sanitize metric values
	metric_series = df["_metric"].copy()
	# Remove inf
	metric_series.replace([math.inf, -math.inf], np.nan, inplace=True)
	# Auto percentile cap (before explicit cap) if requested and no max_metric
	if max_metric is None and auto_cap_percentile is not None:
		try:
			cap_val = metric_series.quantile(auto_cap_percentile / 100.0)
			if math.isfinite(cap_val):
				metric_series = metric_series.clip(upper=cap_val)
		except Exception:
			pass
	if max_metric is not None:
		metric_series = metric_series.clip(upper=max_metric)
	if yscale == "log":
		metric_series[~(metric_series > 0)] = np.nan

	df_plot = df.copy()
	df_plot["_metric_clean"] = metric_series
	df_plot = df_plot[np.isfinite(df_plot["_metric_clean"])].copy()
	if df_plot.empty:
		# Fallback: disable log scale and retry with original finite positives
		df_plot = df.copy()
		df_plot["_metric_clean"] = df_plot["_metric"].replace([math.inf,-math.inf], np.nan)
		df_plot = df_plot[np.isfinite(df_plot["_metric_clean"])].copy()
		yscale = "linear"

	xs = df_plot["human_acc"].tolist()
	ys = df_plot["_metric_clean"].tolist()
	cols = ["green" if b else "red" for b in df_plot["is_correct"]]
	plt.scatter(xs, ys, c=cols, alpha=0.8)
	plt.xlabel("Human Accuracy")
	plt.ylabel(metric.capitalize())
	plt.title(title)

	ax = plt.gca()
	# Determine cap bounds for lines (protect against gigantic outliers)
	if ys:
		finite_ys = [v for v in ys if math.isfinite(v) and (v > 0 if yscale == "log" else True)]
	else:
		finite_ys = []
	if finite_ys:
		perc_cap = np.nanpercentile(finite_ys, 99.9)
		cap_upper = perc_cap if perc_cap > 0 else max(finite_ys)
		cap_upper = min(cap_upper, max(finite_ys))
		# Hard safety ceiling to avoid log locator overflow
		if cap_upper > 1e120:
			cap_upper = 1e120
		cap_lower = (min([v for v in finite_ys if v > 0]) if yscale == "log" else min(finite_ys))
		# Apply y-limit early to keep axis sane
		try:
			ax.set_ylim(cap_lower, cap_upper)
		except Exception:
			pass
	else:
		cap_upper = None
	# Horizontal mean lines (logprob aggregated then transformed if perplexity)
	if not df_plot.empty and cap_upper is not None:
		grp_lp_full = df_plot.groupby("is_correct")["avg_logprob"].mean()
		for label_bool, lp in grp_lp_full.items():
			if not math.isfinite(lp):
				continue
			raw_val = math.exp(-lp) if metric == "perplexity" else lp
			val = raw_val
			if not math.isfinite(val) or val <= 0:
				continue
			# Cap horizontal line at cap_upper
			if val > cap_upper:
				val_capped = cap_upper
			else:
				val_capped = val
			label = "Correct" if label_bool else "Wrong"
			color = "green" if label_bool else "red"
			try:
				ax.axhline(val_capped, color=color, linestyle="--", linewidth=1.5, alpha=0.85)
			except Exception:
				continue
			xmin, xmax = ax.get_xlim()
			if abs(raw_val - val_capped) < 1e-9:
				# No clipping difference
				disp = f"{val_capped:.4g}"
			else:
				if show_raw_means:
					disp = f"{val_capped:.4g} (raw {raw_val:.2e}) (vis)"
				else:
					disp = f"{val_capped:.4g} (vis)"
			ax.text(
				xmin + (xmax - xmin) * 0.01,
				val_capped,
				f"{label} mean: {disp}",
				va="bottom",
				ha="left",
				fontsize=9,
				color=color,
				bbox=dict(facecolor="white", alpha=0.5, edgecolor="none"),
			)
	# Vertical mean human_acc lines
	if not df_plot.empty:
		grp_x = df_plot.groupby("is_correct")["human_acc"].mean()
		ymin, ymax_cur = ax.get_ylim()
		for label_bool, xval in grp_x.items():
			if not math.isfinite(xval):
				continue
			label = "Correct" if label_bool else "Wrong"
			color = "green" if label_bool else "red"
			ax.axvline(xval, color=color, linestyle=":", linewidth=1.5, alpha=0.85)
			ax.text(
				xval,
				ymax_cur - (ymax_cur - ymin) * 0.05,
				f"{xval:.4g}",
				va="top",
				ha="center",
				fontsize=9,
				color=color,
				rotation=90,
				bbox=dict(facecolor="white", alpha=0.5, edgecolor="none"),
			)

	if yscale == "log" and ys and all(v > 0 for v in ys if math.isfinite(v)):
		try:
			plt.yscale("log")
		except Exception:
			# Fallback to linear if log scaling fails
			pass

	if ymax_pctl is not None and ys:
		q = pd.Series(ys).quantile(ymax_pctl / 100.0)
		if math.isfinite(q):
			ax.set_ylim(top=float(q))

	if stats_annot:
		ax.text(
			0.01,
			0.99,
			stats_annot,
			transform=ax.transAxes,
			va="top",
			ha="left",
			fontsize=9,
			bbox=dict(facecolor="white", alpha=0.75, boxstyle="round"),
		)

	try:
		plt.tight_layout()
	except Exception:
		pass
	out_png.parent.mkdir(parents=True, exist_ok=True)
	plt.savefig(out_png, dpi=150)
	plt.close()


def _save_csv(df: pd.DataFrame, path: Path):
	path.parent.mkdir(parents=True, exist_ok=True)
	cols = ["id","human_acc","avg_logprob","perplexity","is_correct"]
	df[cols].to_csv(path, index=False)


def plot(
	model: str,
	locale: str = "en",
	splits: str = "['dev']",
	subjects: str = "['Architectural_Planning']",
	prompt: str = "mcqa",
	metric: str = "perplexity",
	avg_key: str | None = None,
	aggregate: bool = True,
    yscale: str = "linear",
    ymax_pctl: float | None = None,
    exclude_top_n: int = 0,
    winsorize: str | None = None,  # e.g. "1,99"
    drop_outliers_iqr: float | None = None,
    save_stats_csv: str | None = None,
    max_metric: float | None = None,
    auto_cap_percentile: float | None = 99.9,
    show_raw_means: bool = False,
) -> str:
	"""Generate perplexity (or avg_logprob) plots for specified model outputs.

	Parameters
	----------
	model : model folder name (e.g., gpt-4.1)
	locale : locale code (e.g., en)
	splits : stringified Python list of splits
	subjects : stringified Python list of subject folder names
	prompt : prompt folder (mcqa or test)
	metric : perplexity or avg_logprob
	avg_key : optional custom dotted path for avg_logprob extraction
	aggregate : if True produce combined ALL subject view per split
	"""
	try:
		splits_list = ast.literal_eval(splits) if isinstance(splits, str) else splits
	except Exception:
		splits_list = [s.strip() for s in splits.split(",") if s.strip()]
	try:
		subjects_list = ast.literal_eval(subjects) if isinstance(subjects, str) else subjects
	except Exception:
		subjects_list = [s.strip() for s in subjects.split(",") if s.strip()]

	mapping = _discover_output_jsons(prompt, locale, model, splits_list, subjects_list)
	if not mapping:
		return "No matching output.json files found."

	outputs: List[str] = []
	def _apply_filters(df: pd.DataFrame) -> pd.DataFrame:
		mcol = df["_metric"].copy()
		# Exclude top N
		if exclude_top_n > 0 and len(df) > exclude_top_n:
			keep_idx = mcol.nsmallest(len(df) - exclude_top_n).index
			df = df.loc[keep_idx].copy()
		# Winsorize
		if winsorize:
			try:
				lo_s, hi_s = winsorize.split(",")
				lo_p, hi_p = float(lo_s), float(hi_s)
				lo_v = mcol.quantile(lo_p / 100.0)
				hi_v = mcol.quantile(hi_p / 100.0)
				df["_metric"] = df["_metric"].clip(lo_v, hi_v)
			except Exception:
				pass
		# IQR outlier drop
		if drop_outliers_iqr and len(df) > 4:
			q1 = mcol.quantile(0.25)
			q3 = mcol.quantile(0.75)
			iqr = q3 - q1
			th = drop_outliers_iqr * iqr
			low, high = q1 - th, q3 + th
			df = df[(df["_metric"] >= low) & (df["_metric"] <= high)].copy()
		return df

	def _stats_annotation(df: pd.DataFrame) -> Tuple[str, Optional[pd.DataFrame]]:
		mask = np.isfinite(df["perplexity"]) & (df["perplexity"] > 0)
		if mask.any():
			grp = df.loc[mask].groupby("is_correct")["perplexity"].agg(count="count", mean="mean", median="median", std="std")
			lines = []
			for b, row in grp.iterrows():
				label = "Correct" if b else "Wrong"
				lines.append(f"{label} mean: {row['mean']:.4g}")
			return "\n".join(lines), grp
		return "", None

	for (split, subj), path in mapping.items():
		records = _load_output_list(path)
		df = _process_records(records, metric=metric, avg_key=avg_key)
		df = _apply_filters(df)
		annot, stats_df = _stats_annotation(df)
		out_dir = OUTPUT_ROOT / "dev" / model / split / subj
		png_path = out_dir / f"perplexity_{df.attrs['metric_name']}.png"
		csv_path = out_dir / f"perplexity_{df.attrs['metric_name']}.csv"
		_plot(
			df,
			f"{model} – {split} – {subj}",
			png_path,
			yscale=yscale,
			ymax_pctl=ymax_pctl,
			stats_annot=annot,
			max_metric=max_metric,
			auto_cap_percentile=auto_cap_percentile,
			show_raw_means=show_raw_means,
		)
		_save_csv(df, csv_path)
		if save_stats_csv and stats_df is not None:
			stats_path = out_dir / f"stats_{df.attrs['metric_name']}.csv"
			stats_df.to_csv(stats_path)
		outputs.append(str(png_path))

	if aggregate:
		# Aggregate per split across subjects
		by_split: Dict[str, List[pd.DataFrame]] = {}
		for (split, subj), path in mapping.items():
			records = _load_output_list(path)
			df = _process_records(records, metric=metric, avg_key=avg_key)
			df = _apply_filters(df)
			by_split.setdefault(split, []).append(df)
		for split, dfs in by_split.items():
			if dfs:
				df_all = pd.concat(dfs, ignore_index=True)
				out_dir = OUTPUT_ROOT / "dev" / model / split / "ALL"
				png_path = out_dir / f"perplexity_{dfs[0].attrs['metric_name']}.png"
				csv_path = out_dir / f"perplexity_{dfs[0].attrs['metric_name']}.csv"
				annot, stats_df = _stats_annotation(df_all)
				_plot(
					df_all,
					f"{model} – {split} – ALL",
					png_path,
					yscale=yscale,
					ymax_pctl=ymax_pctl,
					stats_annot=annot,
					max_metric=max_metric,
					auto_cap_percentile=auto_cap_percentile,
					show_raw_means=show_raw_means,
				)
				_save_csv(df_all, csv_path)
				if save_stats_csv and stats_df is not None:
					stats_path = out_dir / f"stats_{dfs[0].attrs['metric_name']}.csv"
					stats_df.to_csv(stats_path)
				outputs.append(str(png_path))

	return "Generated: " + ", ".join(outputs)


def main():  # Fire entry
	from fire import Fire
	Fire({"plot": plot})


if __name__ == "__main__":
	main()

