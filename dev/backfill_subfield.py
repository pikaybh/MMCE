"""
Backfill subfield/field/subject into existing output.json files.

For each output/<prompt>/<locale>/<model>/<split>/<subject>/output.json, this script:
  - Loads the original dataset for (subject, split) using DS_PATH/DS_CACHE_PATH and MMCE features
  - Builds id -> {subfield, field, subject} mapping
  - Updates each record (in-place) to add missing keys

Usage:
  uv run dev/backfill_subfield.py --root output/mcqa/en --models gemini-2.5-pro --splits test --subjects Domain_Reasoning

Notes:
  - Safe write with a .bak file alongside the original
  - Skips files that already have subfield for all entries
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple


def _load_id_meta_map(subject: str, split: str) -> Dict[str, Dict[str, str]] | None:
    """Load id->meta mapping using online cache first; fallback to local Arrow files.

    Order:
      1) datasets.load_dataset with DS_PATH/DS_CACHE_PATH and MMCE features
      2) Offline: scan LOCAL_DS_CACHE (default: <repo>/.cache) for
         .cache/pikaybh___kocem_v2/<subject-*>/0.0.0/*/kocem_v2-<split>.arrow
    """
    # Online/cached path
    try:
        from datasets import load_dataset, Dataset as HFDataset  # type: ignore
        from app.utils.ds import call_features
        ds_path = os.getenv("DS_PATH", "pikaybh/MMCE")
        ds_cache = os.getenv("DS_CACHE_PATH")
        try:
            ds = load_dataset(
                path=ds_path,
                name=subject,
                split=split,
                cache_dir=ds_cache,
                verification_mode="no_checks",
                features=call_features(subject),
            )
        except Exception:
            ds = None
        if ds is not None:
            m: Dict[str, Dict[str, str]] = {}
            for row in ds:
                sid = row.get("id")
                if isinstance(sid, str):
                    m[sid] = {
                        "subject": row.get("subject") or subject,
                        "field": row.get("field") or "",
                        "subfield": (row.get("subfield") or "").strip(),
                    }
            return m
    except Exception:
        # Will try offline fallback
        pass

    # Offline Arrow fallback
    try:
        import datasets  # type: ignore
        from pathlib import Path as _Path
        cache_root = _Path(os.getenv("LOCAL_DS_CACHE", str(_Path.cwd() / ".cache")))
        base = cache_root / "pikaybh___kocem_v2"
        if not base.exists():
            return None
        # Find subject dir like <subject>-<hash>
        candidates = list(base.glob(f"{subject}-*"))
        for subj_dir in candidates:
            # Expect 0.0.0/<commit> structure
            version_root = subj_dir / "0.0.0"
            if not version_root.exists():
                continue
            for commit_dir in version_root.iterdir():
                if not commit_dir.is_dir():
                    continue
                arrow_path = commit_dir / f"kocem_v2-{split}.arrow"
                if arrow_path.exists():
                    ds = datasets.Dataset.from_file(str(arrow_path))
                    m: Dict[str, Dict[str, str]] = {}
                    for row in ds:
                        sid = row.get("id")
                        if isinstance(sid, str):
                            m[sid] = {
                                "subject": row.get("subject") or subject,
                                "field": row.get("field") or "",
                                "subfield": (row.get("subfield") or "").strip(),
                            }
                    return m if m else None
        return None
    except Exception:
        return None


def _iter_models(root: Path):
    for p in root.iterdir():
        if p.is_dir():
            yield p


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Backfill subfield into output.json files")
    p.add_argument("--root", default="output/mcqa/en", help="Base directory under which model folders exist")
    p.add_argument("--models", nargs="*", default=None, help="Restrict to specific model folder names")
    p.add_argument("--splits", nargs="*", default=["dev", "val", "test"], help="Splits to process")
    p.add_argument("--subjects", nargs="*", default=None, help="Restrict to subject folders; defaults to all found")
    p.add_argument("--dry-run", action="store_true", help="Do not write changes, only report")
    return p.parse_args(argv)


def main(argv: List[str] | None = None) -> None:
    args = parse_args(argv)
    root = Path(args.root)
    models = set(args.models) if args.models else None
    splits = set(args.splits)
    subjects_filter = set(args.subjects) if args.subjects else None

    changed_files = 0
    for model_dir in _iter_models(root):
        if models and model_dir.name not in models:
            continue
        for split_dir in model_dir.iterdir():
            if not split_dir.is_dir() or split_dir.name not in splits:
                continue
            for subj_dir in split_dir.iterdir():
                if not subj_dir.is_dir():
                    continue
                subject = subj_dir.name
                if subjects_filter and subject not in subjects_filter:
                    continue
                out_path = subj_dir / "output.json"
                if not out_path.is_file():
                    continue
                # Load mapping
                id_map = _load_id_meta_map(subject, split_dir.name)
                if not id_map:
                    print(f"[WARN] No dataset mapping for {subject}/{split_dir.name}; skipping {out_path}")
                    continue
                # Load output.json
                try:
                    data = json.loads(out_path.read_text(encoding="utf-8"))
                except Exception as e:
                    print(f"[ERROR] Failed to read {out_path}: {e}")
                    continue
                if not isinstance(data, list):
                    print(f"[WARN] Not a list: {out_path}")
                    continue
                # Check if anything missing
                needs_write = False
                for item in data:
                    if not isinstance(item, dict):
                        continue
                    sid = item.get("id")
                    meta = id_map.get(sid) if isinstance(sid, str) else None
                    if not meta:
                        continue
                    # Fill missing keys
                    for k in ("subject", "field", "subfield"):
                        if not item.get(k):
                            item[k] = meta.get(k)
                            needs_write = True
                if needs_write and not args.dry_run:
                    # backup
                    bak = out_path.with_suffix(".json.bak")
                    try:
                        if not bak.exists():
                            bak.write_text(out_path.read_text(encoding="utf-8"), encoding="utf-8")
                    except Exception:
                        pass
                    out_path.write_text(json.dumps(data, ensure_ascii=False, indent=4), encoding="utf-8")
                    changed_files += 1
                    print(f"[OK] Backfilled: {out_path}")
    print(f"Done. Modified files: {changed_files}")


if __name__ == "__main__":
    main()
