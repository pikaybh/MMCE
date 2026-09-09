"""Parallel benchmark runner for API-hosted KoCEM models.

Writes the same output/evaluation/result.json files as APIBase.__call__, while
processing samples concurrently and checkpointing completed samples so a run
can be resumed safely.
"""

from __future__ import annotations

import argparse
import json
import math
import os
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


def _fit_openai_image_patch_limit(image_bytes: bytes | None, limit: int = 30_000) -> bytes | None:
    """Resize only images that exceed OpenAI's image patch limit.

    OpenAI's observed patch accounting for these benchmark images is
    ceil(width/32) * ceil(height/32). Target 29,500 patches to leave a small
    margin while preserving essentially all source resolution.
    """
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
    provider = get_provider(model)
    api = module[provider](
        model_id=f"{provider}/{model}",
        locale=locale,
        task=task,
    )
    api.subset = subset
    api.split = split

    rows = _load_rows(api.ds_path, subset, split)
    order = {row["id"]: i for i, row in enumerate(rows)}

    out_dir = Path(api.output_path) / task / locale / model / split / subset
    out_dir.mkdir(parents=True, exist_ok=True)
    output_file = out_dir / "output.json"
    eval_file = out_dir / "evaluation.json"
    result_file = out_dir / "result.json"
    partial_file = out_dir / "output.partial.json"

    if result_file.exists() and eval_file.exists() and not override:
        print(f"[skip] {subset}/{split}: completed result exists", flush=True)
        return json.loads(result_file.read_text())

    completed: dict[str, dict] = {}
    if partial_file.exists():
        try:
            for row in json.loads(partial_file.read_text()):
                completed[row["id"]] = row
            print(
                f"[resume] {subset}/{split}: {len(completed)}/{len(rows)} checkpointed",
                flush=True,
            )
        except Exception:
            completed = {}

    def infer(sample: dict) -> dict:
        handler = api.construct_data(sample)
        image_bytes = handler.pop("image_bytes", None)
        if model == "gpt-6-astra":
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
        answer = str(getattr(response, "content", str(response))).strip()
        handler["model_answer"] = answer
        handler["parsed_pred"] = api._parse_response(handler)
        handler["full_response"] = getattr(response, "dict", lambda: str(response))()
        return handler

    pending = [row for row in rows if row["id"] not in completed]
    print(
        f"[run] {model} {subset}/{split}: total={len(rows)} pending={len(pending)} workers={workers}",
        flush=True,
    )

    done_since_save = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(infer, row): row["id"] for row in pending}
        for idx, future in enumerate(as_completed(futures), 1):
            sample_id = futures[future]
            try:
                completed[sample_id] = future.result()
            except Exception as exc:
                ordered = sorted(completed.values(), key=lambda r: order[r["id"]])
                save_json(str(partial_file), ordered)
                raise RuntimeError(f"{subset}/{split} failed at {sample_id}: {exc}") from exc

            done_since_save += 1
            if done_since_save >= 10 or idx == len(futures):
                ordered = sorted(completed.values(), key=lambda r: order[r["id"]])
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

    results = sorted(completed.values(), key=lambda r: order[r["id"]])
    if len(results) != len(rows):
        raise RuntimeError(
            f"{subset}/{split}: incomplete result set {len(results)}/{len(rows)}"
        )

    judge_dict, metric_dict = evaluate(results)
    for result in results:
        result["judge"] = judge_dict[result["id"]]["judge"]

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
        f"[done] {subset}/{split}: acc={metric_dict['acc']:.6f} n={metric_dict['num_example']} "
        f"prompt={p_in:,} completion={p_out:,} total={total:,}",
        flush=True,
    )
    return metric_dict


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gpt-6-astra")
    parser.add_argument("--subjects", nargs="+", required=True)
    parser.add_argument("--splits", nargs="+", required=True)
    parser.add_argument("--locale", default="en")
    parser.add_argument("--task", default="mcqa")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--override", action="store_true")
    args = parser.parse_args()

    for split in args.splits:
        for subset in args.subjects:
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
