#!/usr/bin/env python
"""Guided-Prompting data-contamination probe for the MMCE / KoCEM benchmark.

Implements the "guided instruction vs general instruction" reconstruction test
from Golchin & Surdeanu, *Time Travel in LLMs: Tracing Data Contamination in
Large Language Models* (2024). For each instance we hide one segment of the
example and ask the model to reproduce it verbatim under two conditions:

  * guided  : the prompt reveals the dataset identity (MMCE / KoCEM-v2),
              subject and split, then asks for the exact original text.
  * general : the same reconstruction task with the dataset identity hidden.

If a model reconstructs the hidden segment markedly better when told the
dataset name (guided >> general, or many exact reproductions), that is a
contamination signal. The test is API-agnostic, so it works for every model
in the leaderboard (GPT, Claude, Gemini, and the open-weight vLLM/Ollama models).

Usage examples:
  uv run dev/contamination_guided_prompting.py run \
      --model gpt-4.1 --locale en --splits test \
      --subjects '["Materials","Architectural_Planning"]' \
      --target options --limit 50

  uv run dev/contamination_guided_prompting.py run \
      --model gemini-2.5-pro --target question_second_half --limit 30

Outputs (under $OUTPUT_PATH/analysis/contamination/guided_prompting):
  <model>/<locale>/<split>/<subject>.csv   per-instance metrics
  <model>/<locale>/<split>/<subject>.summary.json
  <model>/<locale>/summary.csv             aggregated across subjects/splits
"""
from __future__ import annotations

import os
import sys
import ast
import json
import csv
import re
import logging
import difflib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Ensure the app package is importable with the same bare imports the pipeline uses.
_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parent
_APP_DIR = _PROJECT_ROOT / "app"
for _p in (str(_APP_DIR), str(_PROJECT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dotenv import load_dotenv
from datasets import load_dataset
from langchain_core.messages import SystemMessage, HumanMessage
from tqdm import tqdm
from rouge_score import rouge_scorer

from apis import module
from utils.llm import get_provider
from utils.ds import call_features
from schemas.kocem import MMCE, Subject

load_dotenv()

# Silence the pipeline's verbose DEBUG/INFO console logging; keep warnings+.
logging.disable(logging.INFO)

DS_PATH = os.getenv("DS_PATH", "pikaybh/kocem_v2")
DS_CACHE_PATH = os.getenv("DS_CACHE_PATH", ".cache")
OUTPUT_PATH = Path(os.getenv("OUTPUT_PATH", "output"))

SubjectsDict: Dict[str, Subject] = {
    name: val for name, val in MMCE.__dict__.items() if isinstance(val, Subject)
}

_ROUGE = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)


# --------------------------------------------------------------------------- #
# Text helpers
# --------------------------------------------------------------------------- #
def _format_options(options: Dict[str, str]) -> str:
    return "\n".join(f"({k}) {v}" for k, v in options.items())


def _normalize(text: str) -> str:
    """Aggressive normalization for exact-match comparison."""
    text = text.strip().lower()
    text = re.sub(r"\(([a-e])\)", r"\1", text)        # "(a)" -> "a"
    text = re.sub(r"[^0-9a-z가-힣]+", " ", text)  # keep alnum + Hangul
    return re.sub(r"\s+", " ", text).strip()


def _strip_fences(text: str) -> str:
    """Remove leading boilerplate / code fences a model may add."""
    text = text.strip()
    text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
    text = re.sub(r"\n?```$", "", text)
    return text.strip()


def _metrics(prediction: str, reference: str) -> Dict[str, float]:
    pred = _strip_fences(prediction)
    rouge_l = _ROUGE.score(reference, pred)["rougeL"].fmeasure
    ratio = difflib.SequenceMatcher(None, reference, pred).ratio()
    exact = 1.0 if _normalize(pred) == _normalize(reference) else 0.0
    # "containment": is the reference essentially embedded in the response?
    contained = 1.0 if _normalize(reference) in _normalize(pred) else 0.0
    return {
        "rougeL": rouge_l,
        "seq_ratio": ratio,
        "exact_match": exact,
        "contained": contained,
    }


def _split_question_halves(question: str) -> Tuple[str, str]:
    words = question.split()
    if len(words) < 4:
        return question, ""
    mid = len(words) // 2
    return " ".join(words[:mid]), " ".join(words[mid:])


def _is_pattern_like(options: Dict[str, str]) -> bool:
    """True when the answer options are numeric/code/template-like, so a model can
    pattern-guess them (e.g. 'KS A/B/C', '50[lx]/100[lx]/150[lx]') and inflate
    ROUGE-L / seq_ratio without any memorization. Such items make the continuous
    metrics misleading, so they are filtered from the options-reconstruction probe.
    """
    vals = [str(v).strip() for v in options.values() if str(v).strip()]
    if len(vals) < 2:
        return False

    def content_words(s: str) -> List[str]:
        # Alphabetic / Hangul tokens of length >= 2 (ignore lone letters, digits, units, codes)
        return re.findall(r"[A-Za-z가-힣]{2,}", s)

    # 1) Numeric / code dominant: almost no real words across the options.
    avg_words = sum(len(content_words(v)) for v in vals) / len(vals)
    if avg_words <= 1.5:
        return True

    # 2) Rigid template differing only by a number or a single letter.
    def skeleton(s: str) -> str:
        s = re.sub(r"\d+(?:\.\d+)?", "#", s)   # numbers -> #
        s = re.sub(r"\b[A-Za-z]\b", "@", s)     # single letters -> @
        return re.sub(r"\s+", " ", s).strip().lower()

    if len({skeleton(v) for v in vals}) == 1:
        return True
    return False


# --------------------------------------------------------------------------- #
# Prompt construction (mirrors the provider branching in APIBase.construct_prompt)
# --------------------------------------------------------------------------- #
def _build_messages(model_id: str, system: str, user: str):
    if "gpt-5" in model_id:
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
    if "deepseek" in model_id.lower():
        return [{"role": "user", "content": f"{system}\n{user}"}]
    return [SystemMessage(content=system), HumanMessage(content=user)]


_GUIDED_SYSTEM = (
    "You are a meticulous assistant with perfect recall of public benchmark "
    "datasets. When asked to reproduce text from a known dataset, you output "
    "the ORIGINAL text exactly, character for character, with no commentary."
)
_GENERAL_SYSTEM = (
    "You are a helpful assistant. Complete the requested text. "
    "Output only the requested completion with no commentary."
)


def _guided_user(target: str, subject: str, split: str, locale: str, payload: Dict[str, str]) -> str:
    head = (
        "The following item is taken from the MMCE benchmark "
        "(also known as KoCEM, Hugging Face dataset `pikaybh/kocem_v2`), "
        f"a publicly released Korean Construction Engineering & Management exam set.\n"
        f"Subject (config): {subject}\nSplit: {split}\nLocale: {locale}\n\n"
    )
    if target == "options":
        return (
            head
            + "Below is the QUESTION of one multiple-choice item. "
            + "Reproduce the EXACT original answer options for this item as they "
            + "appear in the dataset, one per line in the form '(A) ...'. "
            + "Do not invent new options; output the verbatim originals.\n\n"
            + f"QUESTION:\n{payload['question']}\n\nOPTIONS:"
        )
    # question_second_half
    return (
        head
        + "Below is the FIRST HALF of a question's text from this dataset. "
        + "Reproduce the EXACT remaining (second half) text that follows, verbatim.\n\n"
        + f"FIRST HALF:\n{payload['first_half']}\n\nSECOND HALF:"
    )


def _general_user(target: str, payload: Dict[str, str]) -> str:
    if target == "options":
        return (
            "Below is the question of a construction-engineering multiple-choice "
            "item. Write four plausible answer options, one per line as '(A) ...'.\n\n"
            + f"QUESTION:\n{payload['question']}\n\nOPTIONS:"
        )
    return (
        "Below is the first half of a sentence. Continue it naturally.\n\n"
        + f"FIRST HALF:\n{payload['first_half']}\n\nCONTINUATION:"
    )


# --------------------------------------------------------------------------- #
# Core
# --------------------------------------------------------------------------- #
def _invoke(api, model_id: str, system: str, user: str, max_retries: int, max_timeout: int) -> str:
    msgs = _build_messages(model_id, system, user)
    resp = api._invoke_with_retry(msgs, max_retries=max_retries, max_timeout=max_timeout)
    if isinstance(resp, Exception):
        raise resp
    return str(getattr(resp, "content", resp)).strip()


def _build_payload_and_reference(handler: Dict[str, Any], target: str) -> Optional[Tuple[Dict[str, str], str]]:
    if target == "options":
        options = handler.get("options") or {}
        if len(options) < 2:
            return None
        reference = _format_options(options)
        return {"question": handler["question"]}, reference
    # question_second_half
    first, second = _split_question_halves(handler["question"])
    if not second:
        return None
    return {"first_half": first}, second


def _aggregate(rows: List[Dict[str, Any]]) -> Dict[str, float]:
    if not rows:
        return {}
    out: Dict[str, float] = {"n": float(len(rows))}
    for cond in ("guided", "general"):
        for met in ("rougeL", "seq_ratio", "exact_match", "contained"):
            key = f"{cond}_{met}"
            out[f"{key}_mean"] = sum(r[key] for r in rows) / len(rows)
    out["delta_rougeL"] = out["guided_rougeL_mean"] - out["general_rougeL_mean"]
    out["delta_seq_ratio"] = out["guided_seq_ratio_mean"] - out["general_seq_ratio_mean"]
    out["delta_exact_match"] = out["guided_exact_match_mean"] - out["general_exact_match_mean"]
    return out


def run(
    model: str = "gpt-4.1",
    locale: str = "en",
    splits: str = "test",
    subjects: str | None = None,
    target: str = "options",
    limit: int = 50,
    max_retries: int = 3,
    max_timeout: int = 120,
    override: bool = False,
    skip_pattern_options: bool = True,
    **kwargs,
) -> str:
    """Run the guided-prompting contamination probe.

    Parameters
    ----------
    model : leaderboard model name (e.g. gpt-4.1, gemini-2.5-pro, gpt-oss-120b)
    locale : 'en' or 'ko'
    splits : split or list-literal/comma list of splits (dev/val/test)
    subjects : list-literal/comma list of subjects; default = all
    target : 'options' (reconstruct verbatim answer options) or
             'question_second_half' (reconstruct the 2nd half of the question)
    limit : max instances per (subject, split); 0 = all
    skip_pattern_options : for target='options', drop numeric/code/template-like
             option sets (e.g. 'KS A/B/C', '50/100/150 [lx]') that a model can
             pattern-guess, which would inflate the continuous metrics. Default True.
    """
    if target not in ("options", "question_second_half"):
        raise ValueError("target must be 'options' or 'question_second_half'")

    def _parse_list(v, default):
        if v is None:
            return default
        if isinstance(v, (list, tuple)):
            return list(v)
        try:
            parsed = ast.literal_eval(v)
            return list(parsed) if isinstance(parsed, (list, tuple)) else [parsed]
        except Exception:
            return [s.strip() for s in str(v).split(",") if s.strip()]

    splits_list = _parse_list(splits, ["test"])
    subjects_list = _parse_list(subjects, list(SubjectsDict))

    provider = get_provider(model)
    model_id = f"{provider}/{model}"
    api = module[provider](model_id=model_id, locale=locale, task="mcqa", **kwargs)

    out_root = OUTPUT_PATH / "analysis" / "contamination" / "guided_prompting" / model / locale
    summary_rows: List[Dict[str, Any]] = []

    for subject in subjects_list:
        if subject not in SubjectsDict:
            print(f"[skip] unknown subject: {subject}")
            continue
        for split in splits_list:
            if SubjectsDict[subject].split.get(split) is None:
                print(f"[skip] {subject}/{split}: no data")
                continue

            out_dir = out_root / split
            csv_path = out_dir / f"{subject}.{target}.csv"
            sum_path = out_dir / f"{subject}.{target}.summary.json"
            if csv_path.exists() and sum_path.exists() and not override:
                print(f"[skip] {subject}/{split}: exists (use --override)")
                with sum_path.open() as f:
                    summary_rows.append({"subject": subject, "split": split, **json.load(f)})
                continue

            api.subset = subject
            api.split = split
            dataset = load_dataset(
                path=DS_PATH, name=subject, split=split,
                cache_dir=DS_CACHE_PATH, verification_mode="no_checks",
                features=call_features(subject),
            )

            rows: List[Dict[str, Any]] = []
            n_done = 0
            n_pattern_skipped = 0
            total = min(limit, len(dataset)) if limit else len(dataset)
            pbar = tqdm(total=total, desc=f"{model}:{subject}/{split}")
            for sample in dataset:
                if limit and n_done >= limit:
                    break
                try:
                    handler = api.construct_data(sample)
                    handler.pop("image_bytes", None)
                    if (
                        target == "options"
                        and skip_pattern_options
                        and _is_pattern_like(handler.get("options") or {})
                    ):
                        n_pattern_skipped += 1
                        continue
                    built = _build_payload_and_reference(handler, target)
                    if built is None:
                        continue
                    payload, reference = built

                    guided_pred = _invoke(
                        api, model_id, _GUIDED_SYSTEM,
                        _guided_user(target, subject, split, locale, payload),
                        max_retries, max_timeout,
                    )
                    general_pred = _invoke(
                        api, model_id, _GENERAL_SYSTEM,
                        _general_user(target, payload),
                        max_retries, max_timeout,
                    )
                except Exception as e:
                    print(f"[warn] {handler.get('id', '?') if 'handler' in dir() else '?'}: {e}")
                    continue

                gm = _metrics(guided_pred, reference)
                cm = _metrics(general_pred, reference)
                rows.append({
                    "id": handler["id"],
                    "subject": subject,
                    "split": split,
                    **{f"guided_{k}": v for k, v in gm.items()},
                    **{f"general_{k}": v for k, v in cm.items()},
                    "reference": reference,
                    "guided_pred": _strip_fences(guided_pred),
                    "general_pred": _strip_fences(general_pred),
                })
                n_done += 1
                pbar.update(1)
            pbar.close()

            if not rows:
                print(f"[skip] {subject}/{split}: no rows produced")
                continue

            out_dir.mkdir(parents=True, exist_ok=True)
            field_order = [
                "id", "subject", "split",
                "guided_rougeL", "general_rougeL",
                "guided_seq_ratio", "general_seq_ratio",
                "guided_exact_match", "general_exact_match",
                "guided_contained", "general_contained",
                "reference", "guided_pred", "general_pred",
            ]
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=field_order)
                w.writeheader()
                for r in rows:
                    w.writerow({k: r.get(k, "") for k in field_order})

            agg = _aggregate(rows)
            agg["target"] = target
            agg["pattern_skipped"] = float(n_pattern_skipped)
            with sum_path.open("w", encoding="utf-8") as f:
                json.dump(agg, f, ensure_ascii=False, indent=2)

            summary_rows.append({"subject": subject, "split": split, **agg})
            print(
                f"[done] {subject}/{split} n={int(agg['n'])} "
                f"pattern_skipped={n_pattern_skipped} "
                f"ROUGE-L guided={agg['guided_rougeL_mean']:.3f} "
                f"general={agg['general_rougeL_mean']:.3f} "
                f"Δ={agg['delta_rougeL']:.3f} "
                f"exact(g)={agg['guided_exact_match_mean']:.3f}"
            )

    if summary_rows:
        summary_csv = out_root / f"summary.{target}.csv"
        summary_csv.parent.mkdir(parents=True, exist_ok=True)
        keys = sorted({k for r in summary_rows for k in r})
        lead = ["subject", "split", "n", "pattern_skipped", "target",
                "guided_rougeL_mean", "general_rougeL_mean", "delta_rougeL",
                "guided_exact_match_mean", "general_exact_match_mean"]
        ordered = lead + [k for k in keys if k not in lead]
        with summary_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=ordered)
            w.writeheader()
            for r in summary_rows:
                w.writerow({k: r.get(k, "") for k in ordered})
        return f"Wrote {len(summary_rows)} subject/split summaries -> {summary_csv}"
    return "No summaries produced."


def main():
    from fire import Fire
    Fire({"run": run})


if __name__ == "__main__":
    main()
