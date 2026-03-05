#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Process MCQA JSON → CSV + Plot
- Supports local .json or URL
- Primary metric: Perplexity = exp(-avg_logprob)
- Fallback metric: avg_logprob (if no finite positive perplexity)
- Outlier handling: --ymax-pctl, --winsorize, --drop-outliers-iqr, --exclude-top-n
- Schema/probe options: --print-schema, --probe-paths, --avg-key
- Choose metric explicitly with --plot-metric {perplexity,avg_logprob}
- Show mean perplexity by correctness (printed + annotated). Save via --save-stats-csv
- X-axis uses human_acc floats (not integer index)
"""

import argparse, math, sys, os, json, csv
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    import ijson  # type: ignore
except Exception:
    ijson = None
try:
    import requests  # type: ignore
except Exception:
    requests = None

# ================= Helpers =================
CANONICAL_PATTERNS = [
    "full_response.response_metadata.avg_logprobs",
    "full_response.response_metadata.avg_logprob",
    "avg_logprobs",
    "avg_logprob",
    "mean_logprob",
]

def get_nested(d: Dict[str, Any], dotted: str) -> Any:
    cur = d
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur

def find_avg_logprob(item: Dict[str, Any], forced_key: Optional[str] = None) -> Tuple[Optional[float], Optional[str]]:
    if forced_key:
        val = get_nested(item, forced_key)
        if val is not None:
            try:
                return float(val), forced_key
            except Exception:
                return None, forced_key
    for k in CANONICAL_PATTERNS:
        val = get_nested(item, k)
        if val is not None:
            try:
                return float(val), k
            except Exception:
                return None, k
    return None, None

def extract_is_correct(item: Dict[str, Any]) -> Optional[bool]:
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

# ================= Main =================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out_csv", default="cleaned_sorted.csv")
    ap.add_argument("--out_png", default="perplexity_scatter.png")
    ap.add_argument("--yscale", choices=["linear","log"], default="linear")
    ap.add_argument("--plot-metric", choices=["perplexity","avg_logprob"], default="perplexity")
    ap.add_argument("--avg-key", default=None)
    ap.add_argument("--ymax-pctl", type=float, default=None)
    ap.add_argument("--winsorize", nargs=2, type=float, default=None)
    ap.add_argument("--drop-outliers-iqr", type=float, default=None)
    ap.add_argument("--exclude-top-n", type=int, default=0)
    ap.add_argument("--save-removed-csv", default=None)
    ap.add_argument("--save-stats-csv", default=None)
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    # Load
    if args.input.endswith('.json') and os.path.isfile(args.input):
        with open(args.input, 'r', encoding='utf-8') as f:
            data = json.load(f)
    else:
        if not requests: raise RuntimeError("requests required for URL input")
        data = requests.get(args.input).json()
    if not isinstance(data, list):
        raise ValueError("Top-level JSON must be a list")

    rows: List[Dict[str, Any]] = []
    for item in data:
        _id = item.get("id")
        try:
            human_acc = float(item.get("human_acc", float('nan')))
        except Exception:
            human_acc = float('nan')
        avg_lp, _ = find_avg_logprob(item, forced_key=args.avg_key)
        if avg_lp is None:
            ppl = float('nan')
        else:
            try:
                ppl = math.exp(-avg_lp)
            except OverflowError:
                ppl = float('inf')
        is_corr = extract_is_correct(item)
        rows.append({
            'id': _id,
            'human_acc': human_acc,
            'avg_logprob': avg_lp if avg_lp is not None else float('nan'),
            'perplexity': ppl,
            'is_correct': bool(is_corr) if is_corr is not None else False,
        })

    # Sort
    rows.sort(key=lambda r: (math.inf if math.isnan(r['human_acc']) else r['human_acc']))

    # Save CSV
    out_csv = Path(args.out_csv)
    with open(out_csv, 'w', newline='', encoding='utf-8') as wf:
        writer = csv.DictWriter(wf, fieldnames=['id','human_acc','avg_logprob','perplexity','is_correct'])
        writer.writeheader(); writer.writerows(rows)
    print(f"[OK] CSV saved -> {out_csv.resolve()} (rows={len(rows)})")

    df = pd.DataFrame(rows)

    # Stats
    stats_mask = np.isfinite(df['perplexity']) & (df['perplexity'] > 0)
    if stats_mask.any():
        g = df.loc[stats_mask].groupby('is_correct')['perplexity'].agg(count='count', mean='mean', median='median', std='std')
        print('[STATS] Perplexity by correctness:')
        for b, row in g.iterrows():
            label = 'Correct' if b else 'Wrong'
            print(f"  {label} -> n={int(row['count'])}, mean={row['mean']:.6g}, median={row['median']:.6g}, std={row['std']:.6g}")
        if args.save_stats_csv:
            g.to_csv(args.save_stats_csv)
            print(f"[OK] Stats saved -> {Path(args.save_stats_csv).resolve()}")
        ann_text = "\n".join([f"{('Correct' if b else 'Wrong')} mean: {row['mean']:.4g}" for b,row in g.iterrows()])
    else:
        ann_text = ''

    metric = args.plot_metric
    if metric == 'perplexity':
        dfp = df[np.isfinite(df['perplexity']) & (df['perplexity']>0 if args.yscale=='log' else True)].copy()
        if dfp.empty:
            metric = 'avg_logprob'
    if metric == 'avg_logprob':
        dfp = df[np.isfinite(df['avg_logprob']) & (df['avg_logprob']>0 if args.yscale=='log' else True)].copy()
        if dfp.empty:
            print('[WARN] Nothing to plot'); return

    # Exclude top N
    if args.exclude_top_n and len(dfp) > args.exclude_top_n:
        dfp = dfp.drop(dfp[metric].nlargest(args.exclude_top_n).index)

    # Winsorize
    if args.winsorize and len(dfp) > 0:
        p_lo, p_hi = map(float, args.winsorize)
        lo = dfp[metric].quantile(p_lo/100.0)
        hi = dfp[metric].quantile(p_hi/100.0)
        dfp[metric] = dfp[metric].clip(lo, hi)

    # ymax
    ymax=None
    if args.ymax_pctl and len(dfp)>0:
        q = dfp[metric].quantile(args.ymax_pctl/100.0)
        if np.isfinite(q): ymax=float(q)

    xs = dfp['human_acc'].tolist()
    ys = dfp[metric].tolist()
    cols = ['green' if b else 'red' for b in dfp['is_correct']]

    # --- Mean lines parallel to X-axis (compute group means as logprob → perplexity) ---
    mean_lines = {}
    if len(dfp) > 0:
        # compute mean in logprob space, then convert to perplexity
        grp_lp = dfp.groupby('is_correct')['avg_logprob'].mean()
        grp = grp_lp.apply(lambda lp: math.exp(-lp) if pd.notnull(lp) else float('nan'))
        if True in grp.index:
            mean_lines['Correct'] = float(grp.loc[True])
        if False in grp.index:
            mean_lines['Wrong'] = float(grp.loc[False])

    plt.figure(figsize=(10,6))
    plt.scatter(xs, ys, c=cols, alpha=0.8)

    # --- Vertical mean lines for human_acc by correctness ---
    mean_x = {}
    if len(dfp) > 0:
        grp_x = dfp.groupby('is_correct')['human_acc'].mean()
        if True in grp_x.index:
            mean_x['Correct'] = float(grp_x.loc[True])
        if False in grp_x.index:
            mean_x['Wrong'] = float(grp_x.loc[False])
    ax = plt.gca()
    ymin, ymax_cur = ax.get_ylim()
    for label, val in mean_x.items():
        color = 'green' if label == 'Correct' else 'red'
        ax.axvline(val, color=color, linestyle=':', linewidth=1.5, alpha=0.85)
        # label near the top of the plot at the mean_x position
        ax.text(val, ymax_cur - (ymax_cur-ymin)*0.05,
                f"{val:.4g}",
                va='top', ha='center', fontsize=9, color=color,
                rotation=90,
                bbox=dict(facecolor='white', alpha=0.5, edgecolor='none'))
    plt.xlabel('Human Accuracy')
    plt.ylabel(metric.capitalize())
    plt.title(f"{metric.capitalize()} vs Human Accuracy")
    # draw horizontal mean lines
    ax = plt.gca()
    for label, val in mean_lines.items():
        color = 'green' if label == 'Correct' else 'red'
        ax.axhline(val, color=color, linestyle='--', linewidth=1.5, alpha=0.85)
        # place text a little inside the left margin
        xmin, xmax = ax.get_xlim()
        ax.text(xmin + (xmax - xmin) * 0.01, val,
                f"{label} mean: {val:.4g}",
                va='bottom', ha='left', fontsize=9, color=color,
                bbox=dict(facecolor='white', alpha=0.5, edgecolor='none'))
    if args.yscale=='log' and all(v>0 for v in ys):
        plt.yscale('log')
    if ymax is not None:
        plt.ylim(top=ymax)
    if ann_text:
        plt.gca().text(0.01, 0.99, ann_text, transform=plt.gca().transAxes,
                       va='top', ha='left', bbox=dict(facecolor='white', alpha=0.75, boxstyle='round'))
    plt.tight_layout()
    out_png = Path(args.out_png)
    plt.savefig(out_png, dpi=150)
    print(f"[OK] Plot saved -> {out_png.resolve()}")

if __name__ == "__main__":
    main()

