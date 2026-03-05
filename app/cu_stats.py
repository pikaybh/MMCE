#!/usr/bin/env python
from __future__ import annotations

import csv
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple, List


ID_KEYS = ("id", "example_id", "sample_id", "question_id", "uid")
SUBFIELD_KEYS = ("subfield", "sub_field", "subField")
LABELS_KEYS = ("labels", "label", "label_name", "category", "task_label", "tasks")


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _read_output_json(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Unexpected output.json format (not a list): {path}")
    return data


def _bool_from_judge(v: Any) -> Optional[bool]:
    if v is None:
        return None
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    s = str(v).strip().lower()
    if s in ("correct", "true", "yes", "y", "1"):
        return True
    if s in ("wrong", "incorrect", "false", "no", "n", "0"):
        return False
    return None


def _is_correct(rec: Mapping[str, Any]) -> Optional[bool]:
    for k in ("judge", "is_correct", "correct"):
        if k in rec:
            b = _bool_from_judge(rec.get(k))
            if b is not None:
                return b
    return None


def _pick_first_string(v: Any) -> Optional[str]:
    if v is None:
        return None
    if isinstance(v, str):
        s = v.strip()
        return s if s else None
    if isinstance(v, (list, tuple)):
        for item in v:
            if isinstance(item, str) and item.strip():
                return item.strip()
    return None


def _to_str_list(v: Any) -> Optional[List[str]]:
    """Coerce various representations to a list[str].
    - list/tuple: take string-like entries, strip, keep order
    - str: return [str] (no splitting unless explicitly needed later)
    - None/other: None
    """
    if v is None:
        return None
    if isinstance(v, (list, tuple)):
        out: List[str] = []
        for item in v:
            if isinstance(item, str):
                s = item.strip()
                if s:
                    out.append(s)
        return out if out else None
    if isinstance(v, str):
        s = v.strip()
        if not s:
            return None
        # Try JSON decode first
        if s.startswith("[") or s.startswith("{"):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, list):
                    out: List[str] = []
                    for item in parsed:
                        if isinstance(item, str):
                            si = item.strip()
                            if si:
                                out.append(si)
                    if out:
                        return out
            except Exception:
                pass
        # Fallback: split on commas/semicolons/pipes
        for sep in [",", ";", "|"]:
            if sep in s:
                parts = [p.strip() for p in s.split(sep)]
                parts = [p for p in parts if p]
                return parts or None
        # Otherwise treat as single label
        return [s]
    return None


def _try_load_mapping_offline(local_cache: str, subset: str, split: str) -> Dict[str, Dict[str, Any]]:
    """Build id->{subfield, labels} mapping from LOCAL_DS_CACHE Arrow files."""
    try:
        from datasets import Dataset  # type: ignore
    except Exception:
        return {}

    base = Path(local_cache)
    if not base.exists():
        return {}

    mapping: Dict[str, Dict[str, Any]] = {}
    matches = list(base.rglob(f"*/{subset}/**/kocem_v2-{split}.arrow"))
    for arrow_path in matches:
        try:
            ds = Dataset.from_file(str(arrow_path))
            cols = set(ds.column_names)
            if "id" not in cols:
                continue
            # Allow flexible keys for subfield/labels
            sub_key = next((k for k in SUBFIELD_KEYS if k in cols), None)
            lab_key = next((k for k in LABELS_KEYS if k in cols), None)
            for row in ds:
                rid = row.get("id")
                if rid is None:
                    continue
                rid = str(rid)
                sub = _pick_first_string(row.get(sub_key)) if sub_key else None
                labs = _to_str_list(row.get(lab_key)) if lab_key else None
                mapping[rid] = {"subfield": sub, "labels": labs}
        except Exception:
            continue
    return mapping


def _try_load_mapping_online(ds_path: str, subset: str, split: str, cache_dir: Optional[str]) -> Dict[str, Dict[str, Any]]:
    try:
        from datasets import load_dataset  # type: ignore
    except Exception:
        return {}

    try:
        ds = load_dataset(ds_path, subset, split=split, cache_dir=cache_dir)
    except Exception:
        return {}

    cols = set(ds.column_names)
    try:
        ds_len = len(ds)
    except Exception:
        ds_len = -1
    print(f"[DEBUG] HF dataset loaded: repo={ds_path} subset={subset} split={split} rows={ds_len} cols={sorted(list(cols))}")
    if "id" not in cols:
        return {}
    sub_key = next((k for k in SUBFIELD_KEYS if k in cols), None)
    lab_key = next((k for k in LABELS_KEYS if k in cols), None)

    mapping: Dict[str, Dict[str, Any]] = {}
    sample_printed = 0
    for row in ds:
        rid = row.get("id")
        if rid is None:
            continue
        rid = str(rid)
        sub = _pick_first_string(row.get(sub_key)) if sub_key else None
        labs = _to_str_list(row.get(lab_key)) if lab_key else None
        mapping[rid] = {"subfield": sub, "labels": labs}
        if sample_printed < 3:
            print(f"[DEBUG] row id={rid} subfield={sub} labels_raw={row.get(lab_key)} labels_norm={labs}")
            sample_printed += 1
    return mapping


def _load_id_meta(subset: str, split: str) -> Dict[str, Dict[str, Any]]:
    # 1) Offline via LOCAL_DS_CACHE
    local_cache = os.environ.get("LOCAL_DS_CACHE")
    if local_cache:
        mp = _try_load_mapping_offline(local_cache, subset, split)
        if mp:
            print(f"[OK] Loaded id mapping from LOCAL_DS_CACHE: {len(mp)}")
            return mp
        else:
            print("[WARN] LOCAL_DS_CACHE set but no usable Arrow files found.")

    # 2) Online via datasets
    ds_path = os.environ.get("DS_PATH", "pikaybh/kocem_v2")
    ds_cache = os.environ.get("DS_CACHE_PATH")
    mp = _try_load_mapping_online(ds_path, subset, split, ds_cache)
    if mp:
        print(f"[OK] Loaded id mapping from datasets: {len(mp)}")
        return mp

    print("[ERROR] Could not build id mapping from local cache or datasets.")
    return {}


def _aggregate(
    records: Iterable[dict],
    id_meta: Dict[str, Dict[str, Any]],
    index: int = -1,
) -> tuple[Dict[str, tuple[int, int]], Dict[str, tuple[int, int]]]:
    """
    Aggregate micro-accuracy by subfield and labels.

        index semantics (labels list slicing per record):
            -1: use all labels in the record (default)
            >=0: for each record, include only labels[:index+1]
    """
    by_sub: Dict[str, tuple[int, int]] = defaultdict(lambda: (0, 0))
    by_lab: Dict[str, tuple[int, int]] = defaultdict(lambda: (0, 0))
    allow_labels_upto = None if index < 0 else (index + 1)
    rec_list = list(records)
    missing = 0
    matched = 0
    for rec in rec_list:
        if not isinstance(rec, dict):
            continue
        ok = _is_correct(rec)
        if ok is None:
            continue
        rid = rec.get("id")
        rid = str(rid) if rid is not None else None
        meta = id_meta.get(rid, {}) if rid else {}
        sub = meta.get("subfield") or rec.get("subfield") or "(unknown)"
        # labels may be a list in mapping or record
        lab_list: Optional[List[str]] = None
        meta_labs = meta.get("labels") if isinstance(meta, dict) else None
        if meta_labs is not None:
            lab_list = _to_str_list(meta_labs)
        if lab_list is None:
            lab_list = _to_str_list(rec.get("labels"))
        if lab_list is None or len(lab_list) == 0:
            lab_list = ["(unknown)"]
        else:
            matched += 1
        # Apply per-record labels slicing
        selected_labs = lab_list if allow_labels_upto is None else lab_list[:allow_labels_upto]
        if not rid:
            missing += 1
        t, c = by_sub[sub]
        by_sub[sub] = (t + 1, c + (1 if ok else 0))
        for lab in selected_labs:
            t, c = by_lab[lab]
            by_lab[lab] = (t + 1, c + (1 if ok else 0))
    if missing:
        print(f"[WARN] Records missing id: {missing}")
    if allow_labels_upto is not None:
        kept = sum(t for t, _ in by_lab.values())
        print(f"[INFO] Per-record labels slicing: kept up to {allow_labels_upto} labels per record; total label-assignments kept={kept}")
    total_records = sum(t for t, _ in by_sub.values())
    print(f"[DEBUG] Aggregation: total_records={total_records}, records_with_labels={matched}, unique_labels={len(by_lab)}")
    return by_sub, by_lab


def _write_csv(path: Path, model: str, split: str, subject: str, header3: str, counts: Dict[str, tuple[int, int]]):
    _ensure_dir(path.parent)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "split", "subject", header3, "total", "correct", "acc"])
        for key in sorted(counts.keys()):
            tot, cor = counts[key]
            acc = (cor / tot) if tot else 0.0
            w.writerow([model, split, subject, key, tot, cor, f"{acc:.6f}"])
    print(f"[OK] Wrote {path}")


def cu_sub_label_stats(
    root: str = "output/mcqa/en",
    model: str = "gemini-2.5-pro",
    split: str = "test",
    subject: str = "Comprehensive_Understanding",
    outdir: str = "output/analysis",
        index: int = -1,
):
    """
    Compute micro-accuracy by subfield and labels for Comprehensive_Understanding.

    Inputs:
      - root: output root (e.g., output/mcqa/en)
      - model: model directory name
      - split: val|test
      - subject: subject folder name (default: Comprehensive_Understanding)
      - outdir: directory to write CSVs
    - index: -1 to include all labels per record; >=0 to include only first (index+1) labels per record

    Outputs:
      - {outdir}/cu_subfield.csv
      - {outdir}/cu_labels.csv
    """
    out_json = Path(root) / model / split / subject / "output.json"
    if not out_json.exists():
        raise FileNotFoundError(f"output.json not found: {out_json}")
    records = _read_output_json(out_json)

    id_meta = _load_id_meta(subject, split)
    if not id_meta:
        print("[WARN] Proceeding without id mapping; relying on output.json fields only.")

    by_sub, by_lab = _aggregate(records, id_meta, index=index)
    out_dir = Path(outdir)
    _write_csv(out_dir / "cu_subfield.csv", model, split, subject, "subfield", by_sub)
    _write_csv(out_dir / "cu_labels.csv", model, split, subject, "labels", by_lab)


__all__ = ["cu_sub_label_stats"]
