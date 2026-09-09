#!/usr/bin/env python
"""Min-K%++ (and Min-K%, loss, zlib, perplexity) contamination probe — local backend.

Implements Min-K%++ from Zhang et al., *Min-K%++: Improved Baseline for Detecting
Pre-Training Data from Large Language Models* (2024), faithfully mirroring the
authors' reference scoring (https://github.com/zjysteven/mink-plus-plus, run.py).

Per token t with preceding context, let the model's next-token distribution be
p(.) over the vocabulary and l_t = log p(x_t):
    mu_t    = sum_v p(v) * log p(v)                 # E_vocab[log p]  (= -entropy)
    sigma_t = sqrt( sum_v p(v) * (log p(v))^2 - mu_t^2 )
    z_t     = (l_t - mu_t) / sigma_t                # Min-K%++ standardized score
Min-K%++ = mean of the smallest k% of {z_t}; Min-K% = mean of smallest k% of {l_t}.

mu_t / sigma_t need the FULL vocabulary distribution at each position, so this
requires raw logits — i.e. loading the open-weight model locally with
HuggingFace transformers (a GPU is strongly recommended). Closed APIs and the
vLLM OpenAI endpoint (top-N logprobs only) cannot provide this.

Commands:
  selftest                  # no model: verify the math vs an independent numpy
                            # reference AND a verbatim copy of the authors' lines
  verify                    # reproduce the authors' WikiMIA AUROC and diff against
                            # their published results CSV (sanity-check the impl)
  run                       # score MMCE items with a local model (per subject/split)

Examples:
  uv run dev/contamination_minkpp.py selftest
  uv run dev/contamination_minkpp.py verify --model EleutherAI/pythia-2.8b
  uv run dev/contamination_minkpp.py run --model Qwen/Qwen3-8B \
      --locale en --splits test --control_split val --limit 100
"""
from __future__ import annotations

import os
import sys
import csv
import json
import math
import zlib
import statistics as st
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

import contamination_common as C  # path setup, dataset iter, OUTPUT_PATH, parse_list

RATIOS_FULL = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# --------------------------------------------------------------------------- #
# Core scoring — factored so it can be unit-tested without a model
# --------------------------------------------------------------------------- #
def mink_scores_from_logits(
    logits: torch.Tensor,      # [seq_len, vocab]
    input_ids: torch.Tensor,   # [seq_len]
    ratios: List[float],
) -> Dict[str, float]:
    """Min-K% and Min-K%++ scores for one sequence. Mirrors run.py exactly:
    predict tokens 1..n-1 from positions 0..n-2 (the first token is dropped)."""
    ids = input_ids[1:].unsqueeze(-1)
    probs = F.softmax(logits[:-1], dim=-1)
    log_probs = F.log_softmax(logits[:-1], dim=-1)
    token_log_probs = log_probs.gather(dim=-1, index=ids).squeeze(-1)
    mu = (probs * log_probs).sum(-1)
    sigma = (probs * torch.square(log_probs)).sum(-1) - torch.square(mu)
    mink_plus = (token_log_probs - mu) / sigma.sqrt()

    tlp = token_log_probs.detach().cpu().numpy()
    mpp = mink_plus.detach().cpu().numpy()
    out: Dict[str, float] = {}
    for r in ratios:
        k = int(len(tlp) * r)
        out[f"mink_{r}"] = float(np.mean(np.sort(tlp)[:k])) if k > 0 else float("nan")
        out[f"mink++_{r}"] = float(np.mean(np.sort(mpp)[:k])) if k > 0 else float("nan")
    return out


def score_text(model, tokenizer, text: str, ratios: List[float]) -> Dict[str, float]:
    input_ids = torch.tensor(tokenizer.encode(text)).unsqueeze(0).to(model.device)
    with torch.no_grad():
        outputs = model(input_ids, labels=input_ids)
    loss, logits = outputs[:2]
    ll = -loss.item()
    scores: Dict[str, float] = {
        "n_tokens": float(input_ids.shape[1]),
        "loss": ll,
        "ppl": math.exp(loss.item()) if loss.item() < 700 else float("inf"),
        "zlib": ll / len(zlib.compress(bytes(text, "utf-8"))),
    }
    scores.update(mink_scores_from_logits(logits[0], input_ids[0], ratios))
    return scores


def _load_model(name: str, half: bool = False, int8: bool = False):
    kwargs: Dict[str, Any] = {}
    if int8:
        kwargs = dict(load_in_8bit=True, torch_dtype=torch.bfloat16)
    elif half:
        kwargs = dict(torch_dtype=torch.bfloat16)
    from transformers import AutoTokenizer, AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(name, return_dict=True, **kwargs)
    if not int8:
        model = model.to(DEVICE)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(name)
    return model, tokenizer


# --------------------------------------------------------------------------- #
# selftest: prove the math without a model
# --------------------------------------------------------------------------- #
def _numpy_reference(logits_np: np.ndarray, ids_np: np.ndarray, ratios: List[float]) -> Dict[str, float]:
    """Independent numpy reimplementation of the scoring (float64)."""
    lg = logits_np[:-1].astype(np.float64)
    lse = np.log(np.exp(lg - lg.max(1, keepdims=True)).sum(1, keepdims=True)) + lg.max(1, keepdims=True)
    log_probs = lg - lse
    probs = np.exp(log_probs)
    nxt = ids_np[1:]
    tlp = log_probs[np.arange(len(nxt)), nxt]
    mu = (probs * log_probs).sum(1)
    sigma = np.sqrt((probs * log_probs ** 2).sum(1) - mu ** 2)
    mpp = (tlp - mu) / sigma
    out = {}
    for r in ratios:
        k = int(len(tlp) * r)
        out[f"mink_{r}"] = float(np.mean(np.sort(tlp)[:k])) if k > 0 else float("nan")
        out[f"mink++_{r}"] = float(np.mean(np.sort(mpp)[:k])) if k > 0 else float("nan")
    return out


def _author_verbatim(logits: torch.Tensor, input_ids_2d: torch.Tensor, ratios: List[float]) -> Dict[str, float]:
    """Verbatim copy of run.py's mink/mink++ block, to prove our refactor is identical."""
    input_ids = input_ids_2d[0][1:].unsqueeze(-1)
    probs = F.softmax(logits[0, :-1], dim=-1)
    log_probs = F.log_softmax(logits[0, :-1], dim=-1)
    token_log_probs = log_probs.gather(dim=-1, index=input_ids).squeeze(-1)
    mu = (probs * log_probs).sum(-1)
    sigma = (probs * torch.square(log_probs)).sum(-1) - torch.square(mu)
    out = {}
    for ratio in ratios:
        k_length = int(len(token_log_probs) * ratio)
        topk = np.sort(token_log_probs.cpu())[:k_length]
        out[f"mink_{ratio}"] = float(np.mean(topk)) if k_length > 0 else float("nan")
    mink_plus = (token_log_probs - mu) / sigma.sqrt()
    for ratio in ratios:
        k_length = int(len(mink_plus) * ratio)
        topk = np.sort(mink_plus.cpu())[:k_length]
        out[f"mink++_{ratio}"] = float(np.mean(topk)) if k_length > 0 else float("nan")
    return out


def selftest() -> str:
    torch.manual_seed(0)
    seq, vocab = 17, 128
    logits = torch.randn(seq, vocab)
    ids = torch.randint(0, vocab, (seq,))
    ratios = RATIOS_FULL

    mine = mink_scores_from_logits(logits, ids, ratios)
    author = _author_verbatim(logits.unsqueeze(0), ids.unsqueeze(0), ratios)
    npy = _numpy_reference(logits.numpy(), ids.numpy(), ratios)

    for key in mine:
        a, b, c = mine[key], author[key], npy[key]
        assert abs(a - b) < 1e-6, f"refactor != author at {key}: {a} vs {b}"
        assert abs(a - c) < 1e-4, f"impl != numpy ref at {key}: {a} vs {c}"
    print(f"selftest OK — refactor == author (verbatim) and == independent numpy "
          f"reference across {len(mine)} metrics (seq={seq}, vocab={vocab}, device={DEVICE}).")
    return "selftest passed"


# --------------------------------------------------------------------------- #
# verify: reproduce the authors' WikiMIA AUROC and diff against their CSV
# --------------------------------------------------------------------------- #
def _auroc(scores: List[float], labels: List[int]) -> float:
    from sklearn.metrics import roc_curve, auc
    fpr, tpr, _ = roc_curve(labels, scores)
    return auc(fpr, tpr)


def _fetch_author_csv(model_id: str, dataset: str) -> Optional[Dict[str, float]]:
    url = (f"https://raw.githubusercontent.com/zjysteven/mink-plus-plus/main/"
           f"results/{dataset}/{model_id}.csv")
    try:
        r = C.requests.get(url, timeout=30)
        if r.status_code != 200:
            return None
        ref: Dict[str, float] = {}
        for line in r.text.strip().splitlines()[1:]:
            parts = line.split(",")
            if len(parts) >= 2 and parts[1].endswith("%"):
                ref[parts[0]] = float(parts[1].rstrip("%")) / 100.0
        return ref
    except Exception:
        return None


def verify(
    model: str = "EleutherAI/pythia-2.8b",
    dataset: str = "WikiMIA_length32",
    half: bool = False,
    int8: bool = False,
    compare: bool = True,
    limit: int = 0,
) -> str:
    """Score WikiMIA (which has member/non-member labels) and report AUROC per method,
    side-by-side with the authors' published results when available."""
    from datasets import load_dataset
    print(f"[verify] loading {model} on {DEVICE} ...")
    mdl, tok = _load_model(model, half=half, int8=int8)
    if "paraphrased" in dataset:
        ds = load_dataset("zjysteven/WikiMIA_paraphrased_perturbed", split=dataset)
    else:
        ds = load_dataset("swj0419/WikiMIA", split=dataset)

    method_scores: Dict[str, List[float]] = {}
    labels: List[int] = []
    n = 0
    for ex in tqdm(ds, desc=f"verify:{model.split('/')[-1]}/{dataset}"):
        if limit and n >= limit:
            break
        s = score_text(mdl, tok, ex["input"], RATIOS_FULL)
        for k, v in s.items():
            if k in ("n_tokens", "ppl"):
                continue
            method_scores.setdefault(k, []).append(v)
        labels.append(int(ex["label"]))
        n += 1

    mine = {m: _auroc(v, labels) for m, v in method_scores.items()}
    ref = _fetch_author_csv(model.split("/")[-1], dataset) if compare else None

    print(f"\n{'method':<14}{'mine AUROC':>12}{'author':>10}{'Δ':>9}")
    print("-" * 45)
    worst = 0.0
    for m in sorted(mine):
        line = f"{m:<14}{mine[m]*100:>11.1f}%"
        if ref and m in ref:
            d = mine[m] - ref[m]
            worst = max(worst, abs(d))
            line += f"{ref[m]*100:>9.1f}%{d*100:>+8.1f}"
        print(line)
    if ref:
        print(f"\nmax |Δ AUROC| vs authors = {worst*100:.2f} pp "
              f"(n={n}; expect small if dtype/model match — exact bit-match is not "
              f"guaranteed across hardware).")
    else:
        print(f"\n[verify] no author CSV for '{model.split('/')[-1]}/{dataset}' — reporting mine only.")
    return "verify done"


# --------------------------------------------------------------------------- #
# run: score MMCE items with a local model
# --------------------------------------------------------------------------- #
def _text_for(handler: Dict[str, Any], field: str) -> str:
    if field == "question":
        return handler["question"]
    if field == "question_options":
        return handler["question"] + "\n" + C.format_options(handler.get("options") or {})
    raise ValueError("field must be 'question' or 'question_options'")


def _dist(values: List[float]) -> Dict[str, float]:
    vals = [v for v in values if v == v and v not in (float("inf"), float("-inf"))]
    if not vals:
        return {}
    out = {"n": float(len(vals)), "mean": st.mean(vals), "median": st.median(vals)}
    if len(vals) > 1:
        out["std"] = st.pstdev(vals)
    return out


def run(
    model: str,
    locale: str = "en",
    splits: str = "test",
    control_split: Optional[str] = None,
    subjects: Optional[str] = None,
    field: str = "question",
    ratios: str = "0.1,0.2,0.3",
    limit: int = 100,
    half: bool = False,
    int8: bool = False,
    override: bool = False,
    out_name: Optional[str] = None,
) -> str:
    """Compute Min-K%/Min-K%++/loss/zlib/ppl over MMCE items with a local HF model.

    Parameters
    ----------
    model : HuggingFace model id loaded locally (e.g. Qwen/Qwen3-8B)
    splits : suspect split(s) to score
    control_split : optional baseline split for comparison (less-likely-seen)
    field : 'question' (default) or 'question_options'
    ratios : comma list of k fractions for Min-K%/Min-K%++ (e.g. '0.1,0.2,0.3')
    limit : max items per subject/split (0 = all)
    half/int8 : load model in bfloat16 / 8-bit
    """
    from models import APIBase  # bare instance just for locale-aware data construction
    ratios_list = [float(x) for x in C.parse_list(ratios, [0.1, 0.2, 0.3])]
    splits_list = C.parse_list(splits, ["test"])
    subjects_list = C.parse_list(subjects, list(C.SubjectsDict))

    print(f"[run] loading {model} on {DEVICE} ...")
    mdl, tok = _load_model(model, half=half, int8=int8)
    data_api = APIBase(locale=locale, task="mcqa")

    folder = out_name or model.split("/")[-1]
    out_root = C.OUTPUT_PATH / "analysis" / "contamination" / "minkpp" / folder / locale
    all_splits = list(splits_list) + ([control_split] if control_split else [])
    summary_rows: List[Dict[str, Any]] = []
    metric_cols = ["loss", "ppl", "zlib"] + \
        [f"mink_{r}" for r in ratios_list] + [f"mink++_{r}" for r in ratios_list]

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
            pbar = tqdm(total=total, desc=f"{folder}:{subject}/{split}")
            for handler in C.iter_handlers(data_api, subject, split, limit=limit):
                text = _text_for(handler, field)
                try:
                    s = score_text(mdl, tok, text, ratios_list)
                except Exception as e:
                    print(f"[warn] {handler.get('id','?')}: {e}")
                    continue
                rows.append({"id": handler["id"], "subject": subject, "split": split, **s})
                pbar.update(1)
            pbar.close()
            if not rows:
                print(f"[skip] {subject}/{split}: no rows produced")
                continue

            out_dir.mkdir(parents=True, exist_ok=True)
            cols = ["id", "subject", "split", "n_tokens"] + metric_cols
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader()
                for r in rows:
                    w.writerow({k: r.get(k, "") for k in cols})

            agg: Dict[str, Any] = {"field": field, "n": float(len(rows))}
            for metric in metric_cols:
                for stat, val in _dist([r[metric] for r in rows]).items():
                    agg[f"{metric}_{stat}"] = val
            with sum_path.open("w", encoding="utf-8") as f:
                json.dump(agg, f, ensure_ascii=False, indent=2)
            summary_rows.append({"subject": subject, "split": split, **agg})
            r0 = ratios_list[0]
            print(f"[done] {subject}/{split} n={len(rows)} "
                  f"mink++_{r0}_mean={agg.get(f'mink++_{r0}_mean', float('nan')):.3f} "
                  f"ppl_median={agg.get('ppl_median', float('nan')):.2f}")

    if not summary_rows:
        return "No summaries produced."

    # control-vs-suspect deltas on primary ratio (higher mink++ on test => more likely seen)
    r0 = ratios_list[0]
    if control_split:
        by: Dict[str, Dict[str, Dict[str, Any]]] = {}
        for r in summary_rows:
            by.setdefault(r["subject"], {})[r["split"]] = r
        for subject, per in by.items():
            for sp in splits_list:
                if sp in per and control_split in per:
                    for base in (f"mink++_{r0}", f"mink_{r0}", "loss"):
                        d = per[sp].get(f"{base}_mean")
                        c = per[control_split].get(f"{base}_mean")
                        if d is not None and c is not None:
                            per[sp][f"delta_{base}_vs_{control_split}"] = d - c

    summary_csv = out_root / "summary.csv"
    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in summary_rows for k in r})
    lead = ["subject", "split", "n", "field",
            f"mink++_{r0}_mean", f"mink_{r0}_mean", "loss_mean", "ppl_median"]
    ordered = lead + [k for k in keys if k not in lead]
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=ordered)
        w.writeheader()
        for r in summary_rows:
            w.writerow({k: r.get(k, "") for k in ordered})
    return f"Wrote {len(summary_rows)} subject/split summaries -> {summary_csv}"


def main():
    from fire import Fire
    Fire({"selftest": selftest, "verify": verify, "run": run})


if __name__ == "__main__":
    main()
