#!/usr/bin/env python
"""Min-K% Prob data-contamination probe for the MMCE / KoCEM benchmark.

Implements Min-K% Prob from Shi et al., *Detecting Pretraining Data from Large
Language Models* (2023). For each benchmark item we take the per-token
log-probabilities of the question text under the target model, keep the k% least
likely tokens, and average them. A seen (memorized) text tends to have *fewer*
very-low-probability tokens, so a **higher (less negative) Min-K% Prob** is a
contamination signal.

Requires an open-weight model served by **vLLM** (input-token logprobs via the
/v1/completions echo). Closed APIs and Ollama-served models are not supported.

Because Min-K% Prob has no universal threshold, interpret it *comparatively*:
score the suspect split alongside a control split the model is less likely to
have seen (e.g. `--splits test --control_split val`) and compare the
distributions — a higher test distribution suggests test-set leakage.

Usage:
  uv run dev/contamination_minkprob.py run \
      --model Qwen2.5-VL-7B-Instruct --served_model_name Qwen/Qwen2.5-VL-7B-Instruct \
      --locale en --splits test --control_split val \
      --subjects '["Materials","Architectural_Planning"]' --limit 100

Outputs under $OUTPUT_PATH/analysis/contamination/minkprob/<model>/<locale>/:
  <split>/<subject>.csv          per-item: n_tokens, avg_logprob, ppl, minkprob_10/20
  <split>/<subject>.summary.json per-subject distribution stats
  summary.csv                    aggregated across subjects/splits (+ control deltas)
"""
from __future__ import annotations

import csv
import json
import statistics as st
from pathlib import Path
from typing import Any, Dict, List, Optional

from tqdm import tqdm

import contamination_common as C


def _score_text(text: str, served_model: str, base_url: str, cookie: str,
                cookie_key: Optional[str], timeout: int, ks: List[int]) -> Dict[str, float]:
    out = C.vllm_token_logprobs(text, served_model, base_url=base_url, cookie=cookie,
                                cookie_key=cookie_key, timeout=timeout)
    lps = out["token_logprobs"]
    avg, ppl = C.avg_logprob_ppl(lps)
    row: Dict[str, float] = {"n_tokens": float(len(lps)), "avg_logprob": avg, "ppl": ppl}
    for k in ks:
        row[f"minkprob_{k}"] = C.min_k_prob(lps, k)
    return row


def _text_for(handler: Dict[str, Any], field: str) -> str:
    if field == "question":
        return handler["question"]
    if field == "question_options":
        return handler["question"] + "\n" + C.format_options(handler.get("options") or {})
    raise ValueError("field must be 'question' or 'question_options'")


def _dist(values: List[float]) -> Dict[str, float]:
    vals = [v for v in values if v == v]  # drop NaN
    if not vals:
        return {}
    out = {
        "n": float(len(vals)),
        "mean": st.mean(vals),
        "median": st.median(vals),
        "min": min(vals),
        "max": max(vals),
    }
    if len(vals) > 1:
        out["std"] = st.pstdev(vals)
    s = sorted(vals)
    out["p25"] = s[int(0.25 * (len(s) - 1))]
    out["p75"] = s[int(0.75 * (len(s) - 1))]
    return out


def run(
    model: str,
    served_model_name: Optional[str] = None,
    locale: str = "en",
    splits: str = "test",
    control_split: Optional[str] = None,
    subjects: Optional[str] = None,
    field: str = "question",
    ks: str = "10,20",
    limit: int = 100,
    base_url: Optional[str] = None,
    cookie_key: Optional[str] = None,
    timeout: int = 120,
    override: bool = False,
    **kwargs,
) -> str:
    """Compute Min-K% Prob over MMCE items with a vLLM-served model.

    Parameters
    ----------
    model : leaderboard model name (used for output folder + provider lookup)
    served_model_name : model id the vLLM server expects (default: '<provider>/<model>')
    splits : split or list of splits to score (the suspect set)
    control_split : optional split scored for comparison (less-likely-seen baseline)
    field : 'question' (default) or 'question_options'
    ks : comma list of K percentages, e.g. '10,20'
    limit : max items per subject/split (0 = all)
    base_url : vLLM base url (default: $VLLM_ENDPOINT)
    """
    ks_list = [int(x) for x in C.parse_list(ks, [10, 20])]
    splits_list = C.parse_list(splits, ["test"])
    subjects_list = C.parse_list(subjects, list(C.SubjectsDict))
    base = base_url or C.VLLM_ENDPOINT
    if not base:
        return "No vLLM endpoint configured (set VLLM_ENDPOINT or pass --base_url)."

    api, provider, model_id = C.build_api(model, locale=locale, task="mcqa", **kwargs)
    served = served_model_name or model_id

    out_root = C.OUTPUT_PATH / "analysis" / "contamination" / "minkprob" / model / locale
    all_splits = list(splits_list) + ([control_split] if control_split else [])
    summary_rows: List[Dict[str, Any]] = []

    for subject in subjects_list:
        if subject not in C.SubjectsDict:
            print(f"[skip] unknown subject: {subject}")
            continue
        for split in all_splits:
            if C.SubjectsDict[subject].split.get(split) is None:
                print(f"[skip] {subject}/{split}: no data")
                continue

            out_dir = out_root / split
            csv_path = out_dir / f"{subject}.csv"
            sum_path = out_dir / f"{subject}.summary.json"
            if csv_path.exists() and sum_path.exists() and not override:
                print(f"[skip] {subject}/{split}: exists (use --override)")
                with sum_path.open() as f:
                    summary_rows.append({"subject": subject, "split": split, **json.load(f)})
                continue

            rows: List[Dict[str, Any]] = []
            total = min(limit, C.SubjectsDict[subject].split[split]) if limit else None
            pbar = tqdm(total=total, desc=f"{model}:{subject}/{split}")
            for handler in C.iter_handlers(api, subject, split, limit=limit):
                text = _text_for(handler, field)
                try:
                    scored = _score_text(text, served, base, C.VLLM_COOKIE,
                                         cookie_key, timeout, ks_list)
                except Exception as e:
                    print(f"[warn] {handler.get('id', '?')}: {e}")
                    continue
                rows.append({"id": handler["id"], "subject": subject, "split": split, **scored})
                pbar.update(1)
            pbar.close()

            if not rows:
                print(f"[skip] {subject}/{split}: no rows produced")
                continue

            out_dir.mkdir(parents=True, exist_ok=True)
            cols = ["id", "subject", "split", "n_tokens", "avg_logprob", "ppl"] + \
                   [f"minkprob_{k}" for k in ks_list]
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader()
                for r in rows:
                    w.writerow({k: r.get(k, "") for k in cols})

            agg: Dict[str, Any] = {"field": field}
            for metric in ["avg_logprob", "ppl"] + [f"minkprob_{k}" for k in ks_list]:
                d = _dist([r[metric] for r in rows])
                for stat, val in d.items():
                    agg[f"{metric}_{stat}"] = val
            agg["n"] = float(len(rows))
            with sum_path.open("w", encoding="utf-8") as f:
                json.dump(agg, f, ensure_ascii=False, indent=2)

            summary_rows.append({"subject": subject, "split": split, **agg})
            mk = ks_list[0]
            print(f"[done] {subject}/{split} n={len(rows)} "
                  f"minkprob_{mk}_mean={agg.get(f'minkprob_{mk}_mean', float('nan')):.3f} "
                  f"ppl_median={agg.get('ppl_median', float('nan')):.2f}")

    if not summary_rows:
        return "No summaries produced."

    # Optional control-vs-suspect deltas (per subject, primary K)
    mk = ks_list[0]
    if control_split:
        by = {}
        for r in summary_rows:
            by.setdefault(r["subject"], {})[r["split"]] = r
        for subject, per in by.items():
            for sp in splits_list:
                if sp in per and control_split in per:
                    d = per[sp].get(f"minkprob_{mk}_mean")
                    c = per[control_split].get(f"minkprob_{mk}_mean")
                    if d is not None and c is not None:
                        per[sp][f"delta_minkprob_{mk}_vs_{control_split}"] = d - c

    summary_csv = out_root / "summary.csv"
    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in summary_rows for k in r})
    lead = ["subject", "split", "n", "field",
            f"minkprob_{mk}_mean", f"minkprob_{mk}_median",
            "ppl_median", "avg_logprob_mean"]
    ordered = lead + [k for k in keys if k not in lead]
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=ordered)
        w.writeheader()
        for r in summary_rows:
            w.writerow({k: r.get(k, "") for k in ordered})
    return f"Wrote {len(summary_rows)} subject/split summaries -> {summary_csv}"


def main():
    from fire import Fire
    Fire({"run": run})


if __name__ == "__main__":
    main()
