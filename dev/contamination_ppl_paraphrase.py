#!/usr/bin/env python
"""Perplexity paraphrase contamination probe for the MMCE / KoCEM benchmark.

Idea (cf. PaCoST / neighborhood-comparison contamination tests): if a model has
memorized a benchmark item, it will assign the *exact original wording* an
unusually low perplexity compared with meaning-preserving paraphrases of the
same item. For each question we:

  1. generate N paraphrases with a strong paraphraser model (a closed API model),
  2. score the perplexity of the original and each paraphrase under the TARGET
     model (an open-weight model served by vLLM),
  3. compare: delta = mean(ppl_paraphrase) - ppl_original.

A large positive delta (original much easier than its paraphrases) is a
contamination signal. The target model must be vLLM-served (input-token logprobs
via /v1/completions echo); the paraphraser can be any chat model.

Paraphrases are cached so re-running the scoring does not re-generate them.

Usage:
  uv run dev/contamination_ppl_paraphrase.py run \
      --target_model Qwen2.5-VL-7B-Instruct \
      --served_model_name Qwen/Qwen2.5-VL-7B-Instruct \
      --paraphraser gpt-4.1 --locale en --splits test \
      --subjects '["Materials"]' --n_paraphrases 3 --limit 50

Outputs under $OUTPUT_PATH/analysis/contamination/ppl_paraphrase/<target_model>/<locale>/:
  <split>/<subject>.csv          per-item ppl_orig / ppl_para_* / delta / ratio
  <split>/<subject>.summary.json per-subject aggregates
  summary.csv                    aggregated across subjects/splits
Paraphrase cache:
  $OUTPUT_PATH/analysis/contamination/_paraphrases/<paraphraser>/<locale>/<subject>/<split>/<id>.json
"""
from __future__ import annotations

import csv
import json
import re
import statistics as st
from pathlib import Path
from typing import Any, Dict, List, Optional

from tqdm import tqdm

import contamination_common as C


_PARA_SYSTEM = (
    "You are an expert paraphraser. You rewrite text so the meaning is exactly "
    "preserved but the wording and sentence structure differ. Keep the same "
    "language as the input and keep any numbers, units and technical terms correct."
)


def _para_user(text: str, n: int) -> str:
    return (
        f"Paraphrase the following text {n} different ways. Preserve the exact "
        f"meaning; change the wording. Output exactly {n} lines, numbered '1.' to "
        f"'{n}.', one paraphrase per line, with no other commentary.\n\n"
        f"TEXT:\n{text}"
    )


def _parse_paraphrases(raw: str, n: int) -> List[str]:
    out: List[str] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        line = re.sub(r"^\s*\d+\s*[.)\-:]\s*", "", line)  # strip "1." / "2)" / "3 -"
        line = line.strip().strip("`").strip()
        if line:
            out.append(line)
    return out[:n]


def _get_paraphrases(text: str, n: int, cache_path: Path, para_api, para_model_id: str,
                     max_retries: int, max_timeout: int) -> List[str]:
    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("paraphrases"):
                return cached["paraphrases"][:n]
        except Exception:
            pass
    raw = C.invoke_text(para_api, para_model_id, _PARA_SYSTEM, _para_user(text, n),
                        max_retries=max_retries, max_timeout=max_timeout)
    paras = _parse_paraphrases(raw, n)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps({"original": text, "paraphrases": paras},
                                     ensure_ascii=False, indent=2), encoding="utf-8")
    return paras


def _ppl(text: str, served: str, base: str, cookie_key: Optional[str], timeout: int) -> float:
    out = C.vllm_token_logprobs(text, served, base_url=base, cookie=C.VLLM_COOKIE,
                                cookie_key=cookie_key, timeout=timeout)
    _, ppl = C.avg_logprob_ppl(out["token_logprobs"])
    return ppl


def run(
    target_model: str,
    served_model_name: Optional[str] = None,
    paraphraser: str = "gpt-4.1",
    locale: str = "en",
    splits: str = "test",
    subjects: Optional[str] = None,
    field: str = "question",
    n_paraphrases: int = 3,
    limit: int = 50,
    base_url: Optional[str] = None,
    cookie_key: Optional[str] = None,
    timeout: int = 120,
    max_retries: int = 3,
    override: bool = False,
    **kwargs,
) -> str:
    """Compare original-vs-paraphrase perplexity under a vLLM target model.

    Parameters
    ----------
    target_model : open-weight model whose perplexity is measured (vLLM-served)
    served_model_name : id the vLLM server expects (default '<provider>/<target_model>')
    paraphraser : chat model used to generate paraphrases (default gpt-4.1)
    field : 'question' (default) or 'question_options'
    n_paraphrases : paraphrases generated per item
    limit : max items per subject/split (0 = all)
    """
    if field not in ("question", "question_options"):
        raise ValueError("field must be 'question' or 'question_options'")
    splits_list = C.parse_list(splits, ["test"])
    subjects_list = C.parse_list(subjects, list(C.SubjectsDict))
    base = base_url or C.VLLM_ENDPOINT
    if not base:
        return "No vLLM endpoint configured (set VLLM_ENDPOINT or pass --base_url)."

    target_api, _, target_id = C.build_api(target_model, locale=locale, task="mcqa", **kwargs)
    served = served_model_name or target_id
    para_api, _, para_id = C.build_api(paraphraser, locale=locale, task="mcqa")

    out_root = C.OUTPUT_PATH / "analysis" / "contamination" / "ppl_paraphrase" / target_model / locale
    cache_root = C.OUTPUT_PATH / "analysis" / "contamination" / "_paraphrases" / paraphraser / locale
    summary_rows: List[Dict[str, Any]] = []

    def _text_for(handler: Dict[str, Any]) -> str:
        if field == "question":
            return handler["question"]
        return handler["question"] + "\n" + C.format_options(handler.get("options") or {})

    for subject in subjects_list:
        if subject not in C.SubjectsDict:
            print(f"[skip] unknown subject: {subject}")
            continue
        for split in splits_list:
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
            pbar = tqdm(total=total, desc=f"{target_model}:{subject}/{split}")
            for handler in C.iter_handlers(target_api, subject, split, limit=limit):
                text = _text_for(handler)
                cache_path = cache_root / subject / split / f"{handler['id']}.json"
                try:
                    paras = _get_paraphrases(text, n_paraphrases, cache_path,
                                             para_api, para_id, max_retries, timeout)
                    if not paras:
                        print(f"[warn] {handler['id']}: no paraphrases")
                        continue
                    ppl_orig = _ppl(text, served, base, cookie_key, timeout)
                    ppl_paras = [_ppl(p, served, base, cookie_key, timeout) for p in paras]
                except Exception as e:
                    print(f"[warn] {handler.get('id', '?')}: {e}")
                    continue

                ppl_para_mean = st.mean(ppl_paras)
                ppl_para_min = min(ppl_paras)
                rows.append({
                    "id": handler["id"], "subject": subject, "split": split,
                    "n_para": len(ppl_paras),
                    "ppl_orig": ppl_orig,
                    "ppl_para_mean": ppl_para_mean,
                    "ppl_para_min": ppl_para_min,
                    "delta_mean": ppl_para_mean - ppl_orig,
                    "delta_min": ppl_para_min - ppl_orig,
                    "ratio_mean": (ppl_para_mean / ppl_orig) if ppl_orig else float("nan"),
                })
                pbar.update(1)
            pbar.close()

            if not rows:
                print(f"[skip] {subject}/{split}: no rows produced")
                continue

            out_dir.mkdir(parents=True, exist_ok=True)
            cols = ["id", "subject", "split", "n_para", "ppl_orig", "ppl_para_mean",
                    "ppl_para_min", "delta_mean", "delta_min", "ratio_mean"]
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader()
                for r in rows:
                    w.writerow({k: r.get(k, "") for k in cols})

            def _m(key):
                vals = [r[key] for r in rows if r[key] == r[key]]
                return st.mean(vals) if vals else float("nan")

            agg = {
                "n": float(len(rows)),
                "field": field,
                "n_paraphrases": float(n_paraphrases),
                "ppl_orig_mean": _m("ppl_orig"),
                "ppl_para_mean_mean": _m("ppl_para_mean"),
                "delta_mean_mean": _m("delta_mean"),
                "delta_min_mean": _m("delta_min"),
                "ratio_mean_mean": _m("ratio_mean"),
                "frac_orig_easier": sum(1 for r in rows if r["delta_mean"] > 0) / len(rows),
            }
            with sum_path.open("w", encoding="utf-8") as f:
                json.dump(agg, f, ensure_ascii=False, indent=2)

            summary_rows.append({"subject": subject, "split": split, **agg})
            print(f"[done] {subject}/{split} n={len(rows)} "
                  f"ppl_orig={agg['ppl_orig_mean']:.2f} ppl_para={agg['ppl_para_mean_mean']:.2f} "
                  f"Δmean={agg['delta_mean_mean']:+.2f} orig_easier={agg['frac_orig_easier']:.0%}")

    if not summary_rows:
        return "No summaries produced."

    summary_csv = out_root / "summary.csv"
    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in summary_rows for k in r})
    lead = ["subject", "split", "n", "field", "n_paraphrases",
            "ppl_orig_mean", "ppl_para_mean_mean", "delta_mean_mean",
            "ratio_mean_mean", "frac_orig_easier"]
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
