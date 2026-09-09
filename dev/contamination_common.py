#!/usr/bin/env python
"""Shared helpers for the token-logprob–based contamination probes
(Min-K% Prob and Perplexity paraphrase comparison).

These probes need the per-token log-probabilities of a *given* text under the
target model. Closed chat APIs (GPT/Claude/Gemini) do not expose input-token
logprobs, so scoring is done against an **open-weight model served by vLLM**
via the legacy `/v1/completions` endpoint with `echo=true` (which returns the
prompt tokens' logprobs). Ollama-served models are not supported here because
their OpenAI-compatible layer does not echo prompt logprobs.

Reused by:
  dev/contamination_minkprob.py
  dev/contamination_ppl_paraphrase.py
"""
from __future__ import annotations

import os
import sys
import ast
import math
import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

# --- make the app package importable with the same bare imports the pipeline uses
_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parent
_APP_DIR = _PROJECT_ROOT / "app"
for _p in (str(_APP_DIR), str(_PROJECT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import requests
from dotenv import load_dotenv
from datasets import load_dataset
from langchain_core.messages import SystemMessage, HumanMessage

from apis import module
from utils.llm import get_provider
from utils.ds import call_features
from schemas.kocem import MMCE, Subject

load_dotenv()
logging.disable(logging.INFO)  # silence the pipeline's verbose DEBUG/INFO console logs

DS_PATH = os.getenv("DS_PATH", "pikaybh/kocem_v2")
DS_CACHE_PATH = os.getenv("DS_CACHE_PATH", ".cache")
OUTPUT_PATH = Path(os.getenv("OUTPUT_PATH", "output"))
VLLM_ENDPOINT = os.getenv("VLLM_ENDPOINT", "")
VLLM_COOKIE = os.getenv("VLLM_COOKIE", "")

SubjectsDict: Dict[str, Subject] = {
    name: val for name, val in MMCE.__dict__.items() if isinstance(val, Subject)
}


# --------------------------------------------------------------------------- #
# CLI / misc helpers
# --------------------------------------------------------------------------- #
def parse_list(v, default):
    if v is None:
        return default
    if isinstance(v, (list, tuple)):
        return list(v)
    try:
        parsed = ast.literal_eval(v)
        return list(parsed) if isinstance(parsed, (list, tuple)) else [parsed]
    except Exception:
        return [s.strip() for s in str(v).split(",") if s.strip()]


def build_api(model: str, locale: str = "en", task: str = "mcqa", **kwargs):
    """Return (api, provider, model_id) using the same wiring as run_each."""
    provider = get_provider(model)
    model_id = f"{provider}/{model}"
    api = module[provider](model_id=model_id, locale=locale, task=task, **kwargs)
    return api, provider, model_id


def iter_handlers(api, subject: str, split: str, limit: int = 0) -> Iterable[Dict[str, Any]]:
    """Yield normalized item dicts (id, question, options, ground_truth, ...) for a
    subject/split, reusing the benchmark's locale-aware data construction."""
    api.subset = subject
    api.split = split
    dataset = load_dataset(
        path=DS_PATH, name=subject, split=split,
        cache_dir=DS_CACHE_PATH, verification_mode="no_checks",
        features=call_features(subject),
    )
    n = 0
    for sample in dataset:
        if limit and n >= limit:
            break
        handler = api.construct_data(sample)
        handler.pop("image_bytes", None)
        yield handler
        n += 1


def format_options(options: Dict[str, str]) -> str:
    return "\n".join(f"({k}) {v}" for k, v in options.items())


# --------------------------------------------------------------------------- #
# Closed-model text generation (for paraphrasing); mirrors APIBase.construct_prompt
# --------------------------------------------------------------------------- #
def build_messages(model_id: str, system: str, user: str):
    if "gpt-5" in model_id:
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
    if "deepseek" in model_id.lower():
        return [{"role": "user", "content": f"{system}\n{user}"}]
    return [SystemMessage(content=system), HumanMessage(content=user)]


def invoke_text(api, model_id: str, system: str, user: str,
                max_retries: int = 3, max_timeout: int = 120) -> str:
    msgs = build_messages(model_id, system, user)
    resp = api._invoke_with_retry(msgs, max_retries=max_retries, max_timeout=max_timeout)
    if isinstance(resp, Exception):
        raise resp
    return str(getattr(resp, "content", resp)).strip()


# --------------------------------------------------------------------------- #
# vLLM token-logprob scoring via /v1/completions echo
# --------------------------------------------------------------------------- #
def _completions_endpoint(base_url: str) -> str:
    base = (base_url or "").rstrip("/")
    if base.endswith("/v1/completions"):
        return base
    if base.endswith("/v1/chat/completions"):
        return base[: -len("/chat/completions")] + "/completions"
    if base.endswith("/v1"):
        return f"{base}/completions"
    return f"{base}/v1/completions"


def _cookie_header(cookie: str, cookie_key: Optional[str] = None) -> Dict[str, str]:
    if not cookie:
        return {}
    c = cookie.strip()
    if "=" in c:
        return {"Cookie": c}
    if cookie_key:
        return {"Cookie": f"{cookie_key}={c}"}
    return {"Cookie": c}


def vllm_token_logprobs(
    text: str,
    served_model: str,
    base_url: str = VLLM_ENDPOINT,
    cookie: str = VLLM_COOKIE,
    cookie_key: Optional[str] = None,
    timeout: int = 120,
) -> Dict[str, Any]:
    """Return {'tokens': [...], 'token_logprobs': [...]} for `text` under the served
    model, using the OpenAI-compatible /v1/completions echo. The leading null
    logprob (first token, no context) is dropped."""
    endpoint = _completions_endpoint(base_url)
    headers = {"Content-Type": "application/json", **_cookie_header(cookie, cookie_key)}
    payload = {
        "model": served_model,
        "prompt": text,
        "max_tokens": 0,
        "echo": True,
        "logprobs": 1,
        "temperature": 0.0,
    }
    resp = requests.post(endpoint, json=payload, headers=headers,
                         timeout=timeout if timeout and timeout > 0 else 120)
    data = resp.json()
    if isinstance(data, dict) and (data.get("error") or data.get("detail")):
        raise requests.HTTPError(f"vLLM error: {data.get('error') or data.get('detail')}")
    lp = data["choices"][0]["logprobs"]
    tokens = lp.get("tokens") or []
    token_logprobs = lp.get("token_logprobs") or []
    # First echoed token has null logprob (no preceding context) -> drop aligned pair
    cleaned_tokens, cleaned_lps = [], []
    for tok, val in zip(tokens, token_logprobs):
        if val is None:
            continue
        cleaned_tokens.append(tok)
        cleaned_lps.append(float(val))
    return {"tokens": cleaned_tokens, "token_logprobs": cleaned_lps}


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def min_k_prob(token_logprobs: List[float], k_percent: float) -> float:
    """Min-K% Prob (Shi et al. 2023): mean of the k% lowest token log-probabilities.
    A higher (less negative) value means fewer surprising tokens -> more likely the
    text was seen in pretraining (contamination signal)."""
    if not token_logprobs:
        return float("nan")
    n = max(1, int(len(token_logprobs) * k_percent / 100.0))
    smallest = sorted(token_logprobs)[:n]
    return sum(smallest) / len(smallest)


def avg_logprob_ppl(token_logprobs: List[float]) -> Tuple[float, float]:
    if not token_logprobs:
        return float("nan"), float("nan")
    avg = sum(token_logprobs) / len(token_logprobs)
    try:
        ppl = math.exp(-avg)
    except OverflowError:
        ppl = float("inf")
    return avg, ppl


def _self_test() -> None:
    lps = [-0.1, -3.0, -0.2, -5.0, -0.05, -2.0, -0.3, -4.0, -0.15, -1.0]  # n=10
    assert _completions_endpoint("http://h/v1/chat/completions") == "http://h/v1/completions"
    assert _completions_endpoint("http://h/v1") == "http://h/v1/completions"
    assert _completions_endpoint("http://h") == "http://h/v1/completions"
    # Min-10% -> single smallest (-5.0); Min-20% -> mean of two smallest (-5,-4)
    assert abs(min_k_prob(lps, 10) - (-5.0)) < 1e-9, min_k_prob(lps, 10)
    assert abs(min_k_prob(lps, 20) - (-4.5)) < 1e-9, min_k_prob(lps, 20)
    avg, ppl = avg_logprob_ppl([-1.0, -1.0])
    assert abs(avg + 1.0) < 1e-9 and abs(ppl - math.e) < 1e-9
    print("contamination_common self-test OK")


if __name__ == "__main__":
    _self_test()
