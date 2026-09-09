"""Concurrent MMCE runner for API-hosted models with identity/completeness gates."""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image

from apis import module
from utils.data import save_json
from utils.eval import evaluate
from utils.llm import get_provider

SUBJECTS = [
    "Architectural_Planning",
    "Building_System",
    "Comprehensive_Understanding",
    "Construction_Management",
    "Domain_Reasoning",
    "Drawing_Interpretation",
    "Interior",
    "Materials",
    "Safety_Management",
    "Standard_Nomenclature",
    "Structural_Engineering",
]
SPLITS = ["dev", "val", "test"]


def _load_rows(ds_path: str, subset: str, split: str) -> list[dict]:
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN") or None
    parquet_path = hf_hub_download(
        repo_id=ds_path,
        repo_type="dataset",
        filename=f"{subset}/{split}.parquet",
        token=token,
    )
    return pq.read_table(parquet_path).to_pylist()


def _usage_of(row: dict) -> tuple[int, int, int]:
    raw = row.get("full_response") or {}
    usage = raw.get("usage") or {}
    return (
        int(usage.get("prompt_tokens") or 0),
        int(usage.get("completion_tokens") or 0),
        int(usage.get("total_tokens") or 0),
    )


def _fit_openai_image_patch_limit(
    image_bytes: bytes | None, limit: int = 30_000
) -> bytes | None:
    """Resize only images exceeding the OpenAI image patch ceiling."""
    if not image_bytes:
        return image_bytes
    with Image.open(BytesIO(image_bytes)) as img:
        w, h = img.size
        patches = math.ceil(w / 32) * math.ceil(h / 32)
        if patches <= limit:
            return image_bytes
        scale = math.sqrt(29_500 / patches)
        nw = max(1, int(w * scale))
        nh = max(1, int(h * scale))
        resized = img.resize((nw, nh), Image.Resampling.LANCZOS)
        out = BytesIO()
        source_format = (img.format or "PNG").upper()
        if source_format in {"JPG", "JPEG"}:
            resized.convert("RGB").save(out, format="JPEG", quality=95)
        else:
            resized.save(out, format="PNG")
        return out.getvalue()


def _actual_model(raw: dict) -> str:
    return str((raw or {}).get("model") or "")


def _model_identity_matches(requested: str, actual: str) -> bool:
    """Accept the alias itself or a dated snapshot under the exact alias family."""
    if not actual:
        return False
    return actual == requested or actual.startswith(requested + "-")


def _assert_model_identity(requested: str, raw: dict) -> str:
    actual = _actual_model(raw)
    if not _model_identity_matches(requested, actual):
        raise RuntimeError(
            f"MODEL_ID_MISMATCH requested={requested!r} actual={actual!r}"
        )
    return actual


def _make_api(model: str, locale: str, task: str):
    provider = get_provider(model)
    return module[provider](
        model_id=f"{provider}/{model}",
        locale=locale,
        task=task,
    )


def _infer_one(api, model: str, sample: dict, retries: int, timeout: int) -> dict:
    handler = api.construct_data(sample)
    handler["_mmce_run_key"] = sample.get("_mmce_run_key", sample["id"])
    handler["_mmce_row_index"] = sample.get("_mmce_row_index")
    image_bytes = handler.pop("image_bytes", None)
    if model.startswith("gpt-"):
        image_bytes = _fit_openai_image_patch_limit(image_bytes)
    prompt_msgs = api.construct_prompt(
        question=handler["question"],
        options=handler["options"],
        image_bytes=image_bytes,
    )
    response = api._invoke_with_retry(
        prompt_msgs=prompt_msgs,
        max_retries=retries,
        max_timeout=timeout,
    )
    raw = getattr(response, "dict", lambda: {})()
    _assert_model_identity(model, raw)
    answer = str(getattr(response, "content", str(response))).strip()
    handler["model_answer"] = answer
    handler["parsed_pred"] = api._parse_response(handler)
    handler["full_response"] = raw
    return handler


def preflight(model: str, *, locale: str, task: str, retries: int, timeout: int) -> None:
    """One text and one image request; abort if either returns another model."""
    api = _make_api(model, locale, task)
    api.subset = "Architectural_Planning"
    api.split = "dev"

    text_rows = _load_rows(api.ds_path, "Architectural_Planning", "dev")
    text_sample = text_rows[0]
    handler = api.construct_data(text_sample)
    handler.pop("image_bytes", None)
    prompt = api.construct_prompt(
        question=handler["question"],
        options=handler["options"],
        image_bytes=None,
    )
    response = api._invoke_with_retry(prompt, retries, timeout)
    raw = getattr(response, "dict", lambda: {})()
    actual_text = _assert_model_identity(model, raw)
    print(f"[preflight:text] requested={model} actual={actual_text} PASS", flush=True)

    image_sample = None
    image_subset = None
    for subset in ("Comprehensive_Understanding", "Drawing_Interpretation"):
        api.subset = subset
        api.split = "dev"
        for row in _load_rows(api.ds_path, subset, "dev"):
            h = api.construct_data(row)
            if h.get("image_bytes"):
                image_sample = row
                image_subset = subset
                break
        if image_sample is not None:
            break
    if image_sample is None:
        raise RuntimeError("No image sample found for multimodal preflight")

    h = api.construct_data(image_sample)
    image_bytes = h.pop("image_bytes", None)
    if model.startswith("gpt-"):
        image_bytes = _fit_openai_image_patch_limit(image_bytes)
    prompt = api.construct_prompt(
        question=h["question"], options=h["options"], image_bytes=image_bytes
    )
    response = api._invoke_with_retry(prompt, retries, timeout)
    raw = getattr(response, "dict", lambda: {})()
    actual_image = _assert_model_identity(model, raw)
    print(
        f"[preflight:image] subset={image_subset} requested={model} "
        f"actual={actual_image} PASS",
        flush=True,
    )


def run_subset(
    model: str,
    subset: str,
    split: str,
    *,
    locale: str,
    task: str,
    workers: int,
    retries: int,
    timeout: int,
    override: bool,
) -> dict:
    api = _make_api(model, locale, task)
    api.subset = subset
    api.split = split

    raw_rows = _load_rows(api.ds_path, subset, split)
    id_counts = Counter(str(row["id"]) for row in raw_rows)
    rows = []
    for idx, source_row in enumerate(raw_rows):
        row = dict(source_row)
        original_id = str(row["id"])
        run_key = (
            original_id
            if id_counts[original_id] == 1
            else f"{original_id}#row{idx}"
        )
        row["_mmce_run_key"] = run_key
        row["_mmce_row_index"] = idx
        rows.append(row)
    order = {row["_mmce_run_key"]: row["_mmce_row_index"] for row in rows}

    out_dir = Path(api.output_path) / task / locale / model / split / subset
    out_dir.mkdir(parents=True, exist_ok=True)
    output_file = out_dir / "output.json"
    eval_file = out_dir / "evaluation.json"
    result_file = out_dir / "result.json"
    partial_file = out_dir / "output.partial.json"

    if result_file.exists() and eval_file.exists() and output_file.exists() and not override:
        old = json.loads(output_file.read_text())
        if len(old) == len(rows) and all(
            _model_identity_matches(model, _actual_model(x.get("full_response") or {}))
            for x in old
        ):
            print(f"[skip] {subset}/{split}: valid completed result exists", flush=True)
            return json.loads(result_file.read_text())
        raise RuntimeError(
            f"{subset}/{split}: existing output is incomplete or has wrong model identity; "
            "rerun with --override"
        )

    completed: dict[str, dict] = {}
    if partial_file.exists() and not override:
        try:
            checkpoint_rows = json.loads(partial_file.read_text())
            has_duplicate_ids = any(count > 1 for count in id_counts.values())
            if has_duplicate_ids and any(
                "_mmce_run_key" not in row for row in checkpoint_rows
            ):
                raise ValueError("legacy checkpoint cannot disambiguate duplicate IDs")
            for row in checkpoint_rows:
                _assert_model_identity(model, row.get("full_response") or {})
                run_key = row.get("_mmce_run_key", row["id"])
                completed[run_key] = row
            print(
                f"[resume] {subset}/{split}: {len(completed)}/{len(rows)} checkpointed",
                flush=True,
            )
        except Exception as exc:
            print(
                f"[checkpoint-reset] {subset}/{split}: {exc}",
                flush=True,
            )
            completed = {}

    if override:
        partial_file.unlink(missing_ok=True)

    pending = [row for row in rows if row["_mmce_run_key"] not in completed]
    print(
        f"[run] {model} {subset}/{split}: total={len(rows)} "
        f"pending={len(pending)} workers={workers}",
        flush=True,
    )

    done_since_save = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(_infer_one, api, model, row, retries, timeout): row["_mmce_run_key"]
            for row in pending
        }
        for idx, future in enumerate(as_completed(futures), 1):
            sample_id = futures[future]
            try:
                completed[sample_id] = future.result()
            except Exception as exc:
                ordered = sorted(
                    completed.values(),
                    key=lambda r: order[r.get("_mmce_run_key", r["id"])],
                )
                save_json(str(partial_file), ordered)
                for f in futures:
                    f.cancel()
                raise RuntimeError(f"{subset}/{split} failed at {sample_id}: {exc}") from exc

            done_since_save += 1
            if done_since_save >= 10 or idx == len(futures):
                ordered = sorted(
                    completed.values(),
                    key=lambda r: order[r.get("_mmce_run_key", r["id"])],
                )
                save_json(str(partial_file), ordered)
                done_since_save = 0

            if idx % 25 == 0 or idx == len(futures):
                p_in = p_out = total = 0
                for result in completed.values():
                    a, b, c = _usage_of(result)
                    p_in += a
                    p_out += b
                    total += c
                print(
                    f"[progress] {subset}/{split}: {len(completed)}/{len(rows)} "
                    f"prompt={p_in:,} completion={p_out:,} total={total:,}",
                    flush=True,
                )

    results = sorted(
        completed.values(),
        key=lambda r: order[r.get("_mmce_run_key", r["id"])],
    )
    if len(results) != len(rows):
        raise RuntimeError(f"{subset}/{split}: incomplete {len(results)}/{len(rows)}")
    if [r["id"] for r in results] != [r["id"] for r in rows]:
        raise RuntimeError(f"{subset}/{split}: ordered output IDs do not match dataset rows")
    if len({r["_mmce_run_key"] for r in results}) != len(results):
        raise RuntimeError(f"{subset}/{split}: duplicate internal run keys")
    for r in results:
        _assert_model_identity(model, r.get("full_response") or {})

    eval_samples = []
    for result in results:
        sample = dict(result)
        sample["id"] = result["_mmce_run_key"]
        eval_samples.append(sample)
    judge_dict, metric_dict = evaluate(eval_samples)
    for result in results:
        result["judge"] = judge_dict[result["_mmce_run_key"]]["judge"]

    save_json(str(eval_file), judge_dict)
    save_json(str(output_file), results)
    save_json(str(result_file), metric_dict)
    partial_file.unlink(missing_ok=True)

    p_in = p_out = total = 0
    for result in results:
        a, b, c = _usage_of(result)
        p_in += a
        p_out += b
        total += c
    print(
        f"[done] {subset}/{split}: acc={metric_dict['acc']:.6f} "
        f"n={metric_dict['num_example']} prompt={p_in:,} "
        f"completion={p_out:,} total={total:,}",
        flush=True,
    )
    return metric_dict


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--subjects", nargs="+", default=["all"])
    parser.add_argument("--splits", nargs="+", default=["all"])
    parser.add_argument("--locale", default="en")
    parser.add_argument("--task", default="mcqa")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--override", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--no-preflight", action="store_true")
    args = parser.parse_args()

    subjects = SUBJECTS if args.subjects == ["all"] else args.subjects
    splits = SPLITS if args.splits == ["all"] else args.splits
    unknown_subjects = sorted(set(subjects) - set(SUBJECTS))
    unknown_splits = sorted(set(splits) - set(SPLITS))
    if unknown_subjects or unknown_splits:
        raise SystemExit(
            f"Unknown subjects={unknown_subjects} splits={unknown_splits}"
        )

    print(
        f"[scope] model={args.model} subjects={len(subjects)} "
        f"splits={len(splits)} cells={len(subjects)*len(splits)}",
        flush=True,
    )
    if not args.no_preflight:
        preflight(
            args.model,
            locale=args.locale,
            task=args.task,
            retries=max(1, args.retries),
            timeout=args.timeout,
        )
    if args.preflight_only:
        return

    for split in splits:
        for subset in subjects:
            run_subset(
                args.model,
                subset,
                split,
                locale=args.locale,
                task=args.task,
                workers=max(1, args.workers),
                retries=max(1, args.retries),
                timeout=args.timeout,
                override=args.override,
            )


if __name__ == "__main__":
    main()
