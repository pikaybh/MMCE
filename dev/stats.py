#!/usr/bin/env python
"""
Print number of examples per dataset config (HF config) and split to the console.

Default mode reads from the original dataset on Hugging Face using `datasets.load_dataset`.
Environment variables:
  - DS_PATH: HF dataset repo id (default: pikaybh/kocem_v2)
  - DS_CACHE_PATH or LOCAL_DS_CACHE: cache directory passed to datasets

Usage examples:
        uv run dev/stats.py                 # dataset mode, all known subjects
    uv run dev/stats.py --subjects Comprehensive_Understanding,Drawing_Interpretation
    uv run dev/stats.py --splits dev,val,test
    uv run dev/stats.py --source schema --qlen   # show per-split totals and averages
    uv run dev/stats.py --source dataset --len-exp  # show avg en_explanation length
    uv run dev/stats.py --source schema --dimension  # group rows by dimension instead of subject
    uv run dev/stats.py --source dataset --difficulty  # count difficulty distribution for Domain-specific Knowledge
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List
from pathlib import Path
import sys

# Ensure project root is on sys.path so `app.*` imports work when running as a script
_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# Prefer the in-repo schema to avoid missing/incorrect features on HF
call_features = None  # type: ignore
MMCE = None  # type: ignore
# Direct feature schemas for robust loading without depending on utils.ds import chain
KOCEM_FEATURES = None
DOMAIN_RESONING_FEATURES = None
DRAWING_INTERPRETATION_FEATURES = None
STANDARD_NOMENCLATURE_FEATURES = None
DK_ALT_FEATURES = None  # Alternate features: image as raw binary
_import_errors: List[str] = []
try:
    # Primary import path (most scripts use this)
    from app.utils.ds import call_features  # type: ignore
except Exception as e:
    _import_errors.append(f"app.utils.ds: {e}")
    try:
        # Alternate import path if PYTHONPATH differs
        from utils.ds import call_features  # type: ignore
    except Exception as e2:
        _import_errors.append(f"utils.ds: {e2}")
try:
    from app.schemas.kocem import MMCE  # type: ignore
    from app.schemas.kocem import (  # type: ignore
        KOCEM_FEATURES as _KOCEM_FEATURES,
        DOMAIN_RESONING_FEATURES as _DR_FEATURES,
        DRAWING_INTERPRETATION_FEATURES as _DI_FEATURES,
        STANDARD_NOMENCLATURE_FEATURES as _SN_FEATURES,
    )
    KOCEM_FEATURES = _KOCEM_FEATURES
    DOMAIN_RESONING_FEATURES = _DR_FEATURES
    DRAWING_INTERPRETATION_FEATURES = _DI_FEATURES
    STANDARD_NOMENCLATURE_FEATURES = _SN_FEATURES
except Exception as e:
    _import_errors.append(f"app.schemas.kocem: {e}")
    try:
        from schemas.kocem import MMCE  # type: ignore
        from schemas.kocem import (  # type: ignore
            KOCEM_FEATURES as _KOCEM_FEATURES,
            DOMAIN_RESONING_FEATURES as _DR_FEATURES,
            DRAWING_INTERPRETATION_FEATURES as _DI_FEATURES,
            STANDARD_NOMENCLATURE_FEATURES as _SN_FEATURES,
        )
        KOCEM_FEATURES = _KOCEM_FEATURES
        DOMAIN_RESONING_FEATURES = _DR_FEATURES
        DRAWING_INTERPRETATION_FEATURES = _DI_FEATURES
        STANDARD_NOMENCLATURE_FEATURES = _SN_FEATURES
    except Exception as e2:
        _import_errors.append(f"schemas.kocem: {e2}")

# Precompute schema counts if possible
SCHEMA_COUNTS: Dict[str, Dict[str, int]] = {}
try:
    _Ko = MMCE
    if _Ko is None:
        from app.schemas.kocem import MMCE as _Ko  # type: ignore
    if _Ko is not None:
        for _subj in [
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
        ]:
            try:
                _obj = getattr(_Ko, _subj)
                _meta = getattr(_obj, "split", None)
                if isinstance(_meta, dict):
                    SCHEMA_COUNTS[_subj] = {
                        "dev": int((_meta.get("dev") or 0)),
                        "val": int((_meta.get("val") or 0)),
                        "test": int((_meta.get("test") or 0)),
                    }
            except Exception:
                continue
except Exception:
    pass

# Map subjects to their declared dimension (from MMCE schema)
SUBJECT_TO_DIM: Dict[str, str] = {}
DIMENSION_ORDER: List[str] = []
try:
    _Ko = MMCE
    if _Ko is None:
        from app.schemas.kocem import MMCE as _Ko  # type: ignore
    if _Ko is not None:
        # Build mapping using the canonical SUBJECTS_ORDER to preserve stable ordering
        seen: set[str] = set()
        for _subj in [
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
        ]:
            try:
                _obj = getattr(_Ko, _subj)
                _dim = getattr(_obj, "dimension", None)
                if isinstance(_dim, str):
                    SUBJECT_TO_DIM[_subj] = _dim
                    if _dim not in seen:
                        DIMENSION_ORDER.append(_dim)
                        seen.add(_dim)
            except Exception:
                continue
except Exception:
    # Leave mapping empty; feature will be ignored gracefully
    pass


def _features_for(subset: str):
    """Choose a concrete Features object for the subset."""
    # Prefer utils.ds.call_features if available
    if callable(call_features):
        try:
            return call_features(subset)
        except Exception:
            pass
    # Direct mapping fallbacks
    if subset == "Domain_Reasoning" and DOMAIN_RESONING_FEATURES is not None:
        return DOMAIN_RESONING_FEATURES
    if subset == "Drawing_Interpretation" and DRAWING_INTERPRETATION_FEATURES is not None:
        return DRAWING_INTERPRETATION_FEATURES
    if subset == "Standard_Nomenclature" and STANDARD_NOMENCLATURE_FEATURES is not None:
        return STANDARD_NOMENCLATURE_FEATURES
    return KOCEM_FEATURES


def _features_alt_for(subset: str):
    """Alternate Features for subsets where 'image' is stored as a flat binary column.

    Only used as a fallback if loading with primary features fails.
    """
    global DK_ALT_FEATURES
    if DK_ALT_FEATURES is None:
        try:
            import datasets  # type: ignore
            DK_ALT_FEATURES = datasets.Features({
                "id": datasets.Value("string"),
                "question": datasets.Value("string"),
                "options": datasets.Value("string"),
                "answer": datasets.Value("string"),
                "explanation": datasets.Value("string"),
                # image as binary (not struct)
                "image": datasets.Value("binary"),
                "question_type": datasets.Value("string"),
                "field": datasets.Value("string"),
                "subfield": datasets.Value("string"),
                "korean_national_technical_certification": datasets.Value("string"),
                "exam": datasets.Value("string"),
                "date": datasets.Value("string"),
                "subject": datasets.Value("string"),
                "human_acc": datasets.Value("float64"),
                "difficulty": datasets.Value("string"),
                "answer_key": datasets.Value("string"),
                "ko_question": datasets.Value("string"),
                "en_question": datasets.Value("string"),
                "ko_options": datasets.Value("string"),
                "en_options": datasets.Value("string"),
                "ko_answer": datasets.Value("string"),
                "en_answer": datasets.Value("string"),
                "ko_explanation": datasets.Value("string"),
                "en_explanation": datasets.Value("string"),
                "eval": datasets.Value("string"),
                "eval_loop": datasets.Value("string"),
                "human_feedback": datasets.Value("int64"),
                "field_feedback": datasets.Value("string"),
            })
        except Exception:
            return None
    # Apply to DK-like subsets
    if subset in {
        "Architectural_Planning",
        "Building_System",
        "Construction_Management",
        "Interior",
        "Materials",
        "Safety_Management",
        "Structural_Engineering",
    }:
        return DK_ALT_FEATURES
    return None


# Default subjects sourced from MMCE schema when available; otherwise a conservative fallback.
if MMCE is not None:
    try:
        # Extract declared ClassVar names in definition order
        annotations = getattr(MMCE, "__annotations__", {})  # type: ignore[attr-defined]
        KNOWN_SUBJECTS = [name for name in annotations.keys()]
        # Fallback if annotations not present for some reason
        if not KNOWN_SUBJECTS:
            KNOWN_SUBJECTS = [
                "Architectural_Planning",
                "Building_System",
                "Construction_Management",
                "Comprehensive_Understanding",
                "Drawing_Interpretation",
                "Domain_Reasoning",
                "Industry_Jargon",
                "Interior",
                "Materials",
                "Safety_Management",
                "Structural_Engineering",
                "Standard_Nomenclature",
            ]
    except Exception:
        KNOWN_SUBJECTS = [
            "Comprehensive_Understanding",
            "Drawing_Interpretation",
            "Domain_Reasoning",
            "Standard_Nomenclature",
        ]
else:
    KNOWN_SUBJECTS: List[str] = [
        "Comprehensive_Understanding",
        "Drawing_Interpretation",
        "Domain_Reasoning",
        "Standard_Nomenclature",
    ]

KNOWN_SPLITS: List[str] = ["dev", "val", "test"]
DIFFICULTY_LEVELS: List[str] = ["Easy", "Medium", "Hard"]

# Canonical subject ordering for schema mode (excluding Industry_Jargon which has no splits)
SUBJECTS_ORDER: List[str] = [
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


def _load_count(ds_path: str, subject: str, split: str, cache_dir: str | None, source: str = "schema") -> int:
    try:
        from datasets import load_dataset  # type: ignore
    except Exception:
        # As a last-resort, fall back to declarative counts from MMCE metadata if available
        if MMCE is not None:
            try:
                subj_obj = getattr(MMCE, subject)
                meta = getattr(subj_obj, "split", None)
                if isinstance(meta, dict) and split in meta and isinstance(meta[split], (int, type(None))):
                    return int(meta[split] or 0)
            except Exception:
                pass
        return -1
    try:
        # Use repo-defined Features when available to avoid Arrow/type inference issues on some configs
        features = _features_for(subject)
        if features is not None:
            try:
                ds = load_dataset(
                    path=ds_path,
                    name=subject,
                    split=split,
                    cache_dir=cache_dir,
                    verification_mode="no_checks",
                    features=features,
                )
            except Exception:
                # Retry with alternate features (e.g., image as binary)
                alt = _features_alt_for(subject)
                if alt is not None:
                    try:
                        ds = load_dataset(
                            path=ds_path,
                            name=subject,
                            split=split,
                            cache_dir=cache_dir,
                            verification_mode="no_checks",
                            features=alt,
                        )
                    except Exception:
                        ds = load_dataset(ds_path, subject, split=split, cache_dir=cache_dir)
                else:
                    # Retry without features as a last resort
                    ds = load_dataset(ds_path, subject, split=split, cache_dir=cache_dir)
        else:
            ds = load_dataset(ds_path, subject, split=split, cache_dir=cache_dir)
    except Exception:
        # dataset load failed; possibly due to schema mismatch
        if source in {"schema", "auto"} and MMCE is not None:
            try:
                subj_obj = getattr(MMCE, subject)
                meta = getattr(subj_obj, "split", None)
                if isinstance(meta, dict) and split in meta and isinstance(meta[split], (int, type(None))):
                    return int(meta[split] or 0)
            except Exception:
                pass
        return -1
    try:
        return len(ds)
    except Exception:
        return -1


def _get_configs(ds_path: str) -> List[str]:
    """Discover available dataset configs (HF) for the repo. Falls back to KNOWN_SUBJECTS on failure."""
    try:
        from datasets import get_dataset_config_names  # type: ignore
    except Exception:
        return KNOWN_SUBJECTS
    try:
        names = get_dataset_config_names(ds_path)
        # Ensure deterministic order
        names = sorted(names)
        return names if names else KNOWN_SUBJECTS
    except Exception:
        return KNOWN_SUBJECTS


def _get_config_splits(ds_path: str, config: str) -> List[str]:
    """Return available split names for a given config. Empty list on failure."""
    try:
        from datasets import get_dataset_split_names  # type: ignore
    except Exception:
        return []


def _group_counts_by_dimension(
    counts: Dict[str, Dict[str, int]],
    subjects: List[str],
    splits: List[str],
) -> tuple[Dict[str, Dict[str, int]], List[str]]:
    """Aggregate per-subject counts into per-dimension counts.

    If all contributing subject cells are negative, result cell is -1; otherwise sum of non-negative values.
    Returns (dim_counts, dim_order) limited to dimensions present in provided subjects.
    """
    dim_counts: Dict[str, Dict[str, int]] = {}
    present_dims: List[str] = []
    seen_dims: set[str] = set()
    for subj in subjects:
        dim = SUBJECT_TO_DIM.get(subj, "Unknown")
        if dim not in seen_dims:
            present_dims.append(dim)
            seen_dims.add(dim)
        if dim not in dim_counts:
            dim_counts[dim] = {}
        for sp in splits:
            n = counts.get(subj, {}).get(sp, -1)
            if n >= 0:
                dim_counts[dim][sp] = dim_counts[dim].get(sp, 0) + n
            else:
                # if not yet set, mark as -1; will be replaced if any non-negative arrives
                dim_counts[dim].setdefault(sp, -1)
    # Order by DIMENSION_ORDER when available
    if DIMENSION_ORDER:
        ordered = [d for d in DIMENSION_ORDER if d in seen_dims]
        # include any Unknown or extras at the end
        ordered += [d for d in present_dims if d not in ordered]
        return dim_counts, ordered
    return dim_counts, present_dims


def _group_sums_counts_by_dimension(
    sums: Dict[str, Dict[str, int]],
    cnts: Dict[str, Dict[str, int]],
    subjects: List[str],
    splits: List[str],
) -> tuple[Dict[str, Dict[str, int]], Dict[str, Dict[str, int]], List[str]]:
    """Aggregate per-subject (sum, count) maps into per-dimension maps for weighted averages."""
    dim_sums: Dict[str, Dict[str, int]] = {}
    dim_cnts: Dict[str, Dict[str, int]] = {}
    present_dims: List[str] = []
    seen_dims: set[str] = set()
    for subj in subjects:
        dim = SUBJECT_TO_DIM.get(subj, "Unknown")
        if dim not in seen_dims:
            present_dims.append(dim)
            seen_dims.add(dim)
        if dim not in dim_sums:
            dim_sums[dim] = {}
        if dim not in dim_cnts:
            dim_cnts[dim] = {}
        for sp in splits:
            s = sums.get(subj, {}).get(sp, 0)
            c = cnts.get(subj, {}).get(sp, 0)
            if s > 0 and c > 0:
                dim_sums[dim][sp] = dim_sums[dim].get(sp, 0) + s
                dim_cnts[dim][sp] = dim_cnts[dim].get(sp, 0) + c
            else:
                # Initialize to 0 if not set yet; averages will handle zero counts as '-'
                dim_sums[dim].setdefault(sp, 0)
                dim_cnts[dim].setdefault(sp, 0)
    if DIMENSION_ORDER:
        ordered = [d for d in DIMENSION_ORDER if d in seen_dims]
        ordered += [d for d in present_dims if d not in ordered]
        return dim_sums, dim_cnts, ordered
    return dim_sums, dim_cnts, present_dims
    try:
        return get_dataset_split_names(ds_path, config)
    except Exception:
        return []


def _count_image_rows(ds) -> int:
    """Count rows where 'image' is not null.

    Supports both structured image {bytes, path} and flat binary image columns.
    """
    total = 0
    # Datasets is iterable over Python dict rows
    has_image = "image" in ds.column_names if hasattr(ds, "column_names") else True
    if not has_image:
        return 0
    for row in ds:
        val = row.get("image")
        present = False
        if val is None:
            present = False
        elif isinstance(val, (bytes, bytearray, memoryview)):
            present = len(val) > 0
        elif isinstance(val, dict):
            b = val.get("bytes")
            p = val.get("path")
            if isinstance(b, (bytes, bytearray, memoryview)):
                present = len(b) > 0
            elif isinstance(p, str):
                present = len(p.strip()) > 0
            else:
                present = False
        else:
            # Fallback: treat truthy non-empty strings as present
            if isinstance(val, str):
                present = len(val.strip()) > 0
            else:
                present = bool(val)
        if present:
            total += 1
    return total


def _load_image_count(ds_path: str, subject: str, split: str, cache_dir: str | None) -> int:
    """Load the dataset split and return count of rows with non-null image."""
    try:
        from datasets import load_dataset  # type: ignore
    except Exception:
        return -1
    # Try with primary features, then alt, then no features
    try:
        features = _features_for(subject)
        if features is not None:
            try:
                ds = load_dataset(
                    path=ds_path,
                    name=subject,
                    split=split,
                    cache_dir=cache_dir,
                    verification_mode="no_checks",
                    features=features,
                )
            except Exception:
                alt = _features_alt_for(subject)
                if alt is not None:
                    try:
                        ds = load_dataset(
                            path=ds_path,
                            name=subject,
                            split=split,
                            cache_dir=cache_dir,
                            verification_mode="no_checks",
                            features=alt,
                        )
                    except Exception:
                        ds = load_dataset(ds_path, subject, split=split, cache_dir=cache_dir)
                else:
                    ds = load_dataset(ds_path, subject, split=split, cache_dir=cache_dir)
        else:
            ds = load_dataset(ds_path, subject, split=split, cache_dir=cache_dir)
    except Exception:
        return -1
    try:
        return _count_image_rows(ds)
    except Exception:
        return -1


def _load_split_difficulty_counts(
    ds_path: str,
    subject: str,
    split: str,
    cache_dir: str | None,
) -> Dict[str, int] | None:
    """Return counts of difficulty values for a given subject/split.

    Returns a dict mapping difficulty -> count. Keys include DIFFICULTY_LEVELS found; unknowns are ignored.
    Returns None on dataset load failure.
    """
    try:
        from datasets import load_dataset  # type: ignore
    except Exception:
        return None
    try:
        features = _features_for(subject)
        if features is not None:
            try:
                ds = load_dataset(
                    path=ds_path,
                    name=subject,
                    split=split,
                    cache_dir=cache_dir,
                    verification_mode="no_checks",
                    features=features,
                )
            except Exception:
                alt = _features_alt_for(subject)
                if alt is not None:
                    try:
                        ds = load_dataset(
                            path=ds_path,
                            name=subject,
                            split=split,
                            cache_dir=cache_dir,
                            verification_mode="no_checks",
                            features=alt,
                        )
                    except Exception:
                        ds = load_dataset(ds_path, subject, split=split, cache_dir=cache_dir)
                else:
                    ds = load_dataset(ds_path, subject, split=split, cache_dir=cache_dir)
        else:
            ds = load_dataset(ds_path, subject, split=split, cache_dir=cache_dir)
    except Exception:
        return None

    counts: Dict[str, int] = {k: 0 for k in DIFFICULTY_LEVELS}
    try:
        if hasattr(ds, "column_names") and "difficulty" not in ds.column_names:
            return counts
        for row in ds:
            val = row.get("difficulty")
            if isinstance(val, str):
                key = val.strip()
                # Normalize simple case-insensitivity
                if key.lower() == "easy":
                    counts["Easy"] += 1
                elif key.lower() == "medium":
                    counts["Medium"] += 1
                elif key.lower() == "hard":
                    counts["Hard"] += 1
        return counts
    except Exception:
        return None


def _print_difficulty_table(
    diff_counts: Dict[str, Dict[str, int]],
    splits: List[str],
) -> None:
    """Print difficulty distribution table with rows per difficulty and columns per split plus TOTAL."""
    header = ["Difficulty"] + [s.upper() for s in splits] + ["TOTAL"]
    widths = [max(10, len(h)) for h in header]

    def register(items: List[str]):
        nonlocal widths
        for i, it in enumerate(items):
            widths[i] = max(widths[i], len(it))

    rows: List[List[str]] = []
    col_totals = {sp: 0 for sp in splits}
    grand_total = 0
    for level in DIFFICULTY_LEVELS:
        row = [level]
        rsum = 0
        for sp in splits:
            n = diff_counts.get(sp, {}).get(level, 0)
            row.append(str(n))
            rsum += n
            col_totals[sp] += n
        row.append(str(rsum))
        register(row)
        grand_total += rsum
        rows.append(row)

    # Print
    register(header)
    print(" | ".join(f"{header[i]:<{widths[i]}}" for i in range(len(header))))
    print("-+-".join("-" * w for w in widths))
    for rv in rows:
        print(" | ".join(f"{rv[i]:<{widths[i]}}" for i in range(len(header))))
    total_row = ["TOTAL"] + [str(col_totals[s]) for s in splits] + [str(grand_total)]
    print("-+-".join("-" * w for w in widths))
    print(" | ".join(f"{total_row[i]:<{widths[i]}}" for i in range(len(header))))


def _print_table(counts: Dict[str, Dict[str, int]], subjects: List[str], splits: List[str]) -> None:
    # Header
    header = ["Subject"] + [s.upper() for s in splits] + ["TOTAL"]
    widths = [max(7, len(h)) for h in header]

    def fmt_row(items: List[str]) -> str:
        nonlocal widths
        for i, it in enumerate(items):
            widths[i] = max(widths[i], len(it))
        return " | ".join(items)

    # Compute totals
    split_totals = {s: 0 for s in splits}
    grand_total = 0

    rows: List[List[str]] = []
    for subj in subjects:
        row_vals: List[str] = [subj]
        row_total = 0
        for sp in splits:
            n = counts.get(subj, {}).get(sp, -1)
            cell = str(n) if n >= 0 else "-"
            row_vals.append(cell)
            if n >= 0:
                row_total += n
                split_totals[sp] += n
        row_vals.append(str(row_total))
        grand_total += row_total
        rows.append(row_vals)

    # Print
    print(fmt_row(header))
    print("-+-".join("-" * w for w in widths))
    for rv in rows:
        print(" | ".join(f"{rv[i]:<{widths[i]}}" for i in range(len(header))))
    # Totals row
    total_row = ["TOTAL"] + [str(split_totals[s]) for s in splits] + [str(grand_total)]
    print("-+-".join("-" * w for w in widths))
    print(" | ".join(f"{total_row[i]:<{widths[i]}}" for i in range(len(header))))


def _print_split_summary(counts: Dict[str, Dict[str, int]], subjects: List[str], splits: List[str]) -> None:
    """Print a compact summary per split with total count and average per subject.

    - COUNT: sum of counts across subjects (ignores negatives)
    - AVG_PER_SUBJECT: COUNT divided by number of subjects with non-negative counts
    """
    header = ["Split", "COUNT", "AVG_PER_SUBJECT"]
    widths = [max(5, len(h)) for h in header]

    def register(items: List[str]):
        nonlocal widths
        for i, it in enumerate(items):
            widths[i] = max(widths[i], len(it))

    rows: List[List[str]] = []
    for sp in splits:
        vals = []
        for subj in subjects:
            n = counts.get(subj, {}).get(sp, -1)
            if isinstance(n, int) and n >= 0:
                vals.append(n)
        total = sum(vals)
        avg = (total / len(vals)) if vals else 0.0
        row = [sp.upper(), str(total), f"{avg:.2f}"]
        register(row)
        rows.append(row)

    # Compute overall totals/average across all splits
    overall_total = 0
    overall_subjects = 0
    for subj in subjects:
        subj_total = 0
        valid = False
        for sp in splits:
            n = counts.get(subj, {}).get(sp, -1)
            if isinstance(n, int) and n >= 0:
                subj_total += n
                valid = True
        if valid:
            overall_subjects += 1
            overall_total += subj_total
    overall_avg = (overall_total / overall_subjects) if overall_subjects else 0.0
    total_row = ["TOTAL", str(overall_total), f"{overall_avg:.2f}"]
    register(total_row)

    # Print
    register(header)
    print()
    print("Split summary (count and avg per subject):")
    print(" | ".join(f"{header[i]:<{widths[i]}}" for i in range(len(header))))
    print("-+-".join("-" * w for w in widths))
    for rv in rows:
        print(" | ".join(f"{rv[i]:<{widths[i]}}" for i in range(len(header))))
    print("-+-".join("-" * w for w in widths))
    print(" | ".join(f"{total_row[i]:<{widths[i]}}" for i in range(len(header))))


def _print_table_avg(
    sums: Dict[str, Dict[str, int]],
    counts: Dict[str, Dict[str, int]],
    subjects: List[str],
    splits: List[str],
) -> None:
    """Print table of weighted averages per split and overall.

    - Cell value = sums[subj][split] / counts[subj][split] (if count>0 else '-')
    - Row TOTAL = sum over splits of sums / sum over splits of counts
    - Bottom TOTAL row per split = sum over subjects of sums / sum over subjects of counts
    - Bottom TOTAL row TOTAL = global sums / global counts
    """
    header = ["Subject"] + [s.upper() for s in splits] + ["TOTAL"]
    widths = [max(7, len(h)) for h in header]

    def fmt_cell(v: float | None) -> str:
        return f"{v:.2f}" if v is not None else "-"

    # Prepare totals accumulators
    split_sum_totals = {s: 0 for s in splits}
    split_cnt_totals = {s: 0 for s in splits}
    grand_sum = 0
    grand_cnt = 0

    rows: List[List[str]] = []
    for subj in subjects:
        row_vals: List[str] = [subj]
        row_sum = 0
        row_cnt = 0
        for sp in splits:
            s = sums.get(subj, {}).get(sp, 0)
            c = counts.get(subj, {}).get(sp, 0)
            if c > 0:
                val = s / c
                row_vals.append(fmt_cell(val))
                row_sum += s
                row_cnt += c
                split_sum_totals[sp] += s
                split_cnt_totals[sp] += c
                grand_sum += s
                grand_cnt += c
            else:
                row_vals.append("-")
        row_vals.append(fmt_cell(row_sum / row_cnt) if row_cnt > 0 else "-")
        rows.append(row_vals)

    # Compute column widths
    def register_widths(items: List[str]):
        nonlocal widths
        for i, it in enumerate(items):
            widths[i] = max(widths[i], len(it))

    register_widths(header)
    for rv in rows:
        register_widths(rv)
    total_row_vals = ["TOTAL"]
    for sp in splits:
        s = split_sum_totals[sp]
        c = split_cnt_totals[sp]
        total_row_vals.append(fmt_cell(s / c) if c > 0 else "-")
    total_row_vals.append(fmt_cell(grand_sum / grand_cnt) if grand_cnt > 0 else "-")
    register_widths(total_row_vals)

    # Print
    print(" | ".join(f"{header[i]:<{widths[i]}}" for i in range(len(header))))
    print("-+-".join("-" * w for w in widths))
    for rv in rows:
        print(" | ".join(f"{rv[i]:<{widths[i]}}" for i in range(len(header))))
    print("-+-".join("-" * w for w in widths))
    print(" | ".join(f"{total_row_vals[i]:<{widths[i]}}" for i in range(len(header))))


def _parse_options_len(val) -> int | None:
    """Return the number of elements in en_options value.

    Attempts JSON parse first; falls back to delimiter-based splitting.
    Returns None if cannot determine.
    """
    if val is None:
        return None
    if isinstance(val, (list, tuple)):
        return len(val)
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        # Try JSON
        try:
            obj = json.loads(s)
            if isinstance(obj, list):
                return len(obj)
        except Exception:
            pass
        # Heuristic splitters
        for sep in ["||", "|", ";;", ";", "\n", "@@", "###"]:
            parts = [p.strip() for p in s.split(sep)]
            parts = [p for p in parts if p]
            if len(parts) > 1:
                return len(parts)
        # As a last resort, comma split (may overcount if commas inside items)
        parts = [p.strip() for p in s.split(",")]
        parts = [p for p in parts if p]
        if len(parts) > 1:
            return len(parts)
        return 1  # assume single option string
    return None


def _load_options_stats(ds_path: str, subject: str, split: str, cache_dir: str | None) -> tuple[int, int]:
    """Return (sum_elements, row_count_considered) for en_options.

    Rows with missing/undeterminable en_options are skipped from denominator.
    """
    try:
        from datasets import load_dataset  # type: ignore
    except Exception:
        return (-1, -1)
    # Load with features/alt/no-features like others
    try:
        features = _features_for(subject)
        if features is not None:
            try:
                ds = load_dataset(
                    path=ds_path,
                    name=subject,
                    split=split,
                    cache_dir=cache_dir,
                    verification_mode="no_checks",
                    features=features,
                )
            except Exception:
                alt = _features_alt_for(subject)
                if alt is not None:
                    try:
                        ds = load_dataset(
                            path=ds_path,
                            name=subject,
                            split=split,
                            cache_dir=cache_dir,
                            verification_mode="no_checks",
                            features=alt,
                        )
                    except Exception:
                        ds = load_dataset(ds_path, subject, split=split, cache_dir=cache_dir)
                else:
                    ds = load_dataset(ds_path, subject, split=split, cache_dir=cache_dir)
        else:
            ds = load_dataset(ds_path, subject, split=split, cache_dir=cache_dir)
    except Exception:
        return (-1, -1)
    s = 0
    c = 0
    try:
        col = "en_options" if hasattr(ds, "column_names") and "en_options" in ds.column_names else None
        if col is None:
            # Fallback: some configs (e.g., Standard_Nomenclature) use 'options' as sequence
            col = "options" if hasattr(ds, "column_names") and "options" in ds.column_names else None
        if col is None:
            return (0, 0)
        for row in ds:
            val = row.get(col)
            ln = None
            if col == "options" and isinstance(val, list):
                ln = len(val)
            else:
                ln = _parse_options_len(val)
            if ln is not None:
                s += ln
                c += 1
    except Exception:
        return (-1, -1)
    return (s, c)


def _load_textlen_stats(
    ds_path: str,
    subject: str,
    split: str,
    cache_dir: str | None,
    column: str = "en_explanation",
) -> tuple[int, int]:
    """Return (sum_char_len, row_count_considered) for a text column (default: en_explanation).

    - Only rows with a non-empty string value are counted toward the denominator.
    - Length is computed as number of characters in the stripped string.
    """
    try:
        from datasets import load_dataset  # type: ignore
    except Exception:
        return (-1, -1)
    try:
        features = _features_for(subject)
        if features is not None:
            try:
                ds = load_dataset(
                    path=ds_path,
                    name=subject,
                    split=split,
                    cache_dir=cache_dir,
                    verification_mode="no_checks",
                    features=features,
                )
            except Exception:
                alt = _features_alt_for(subject)
                if alt is not None:
                    try:
                        ds = load_dataset(
                            path=ds_path,
                            name=subject,
                            split=split,
                            cache_dir=cache_dir,
                            verification_mode="no_checks",
                            features=alt,
                        )
                    except Exception:
                        ds = load_dataset(ds_path, subject, split=split, cache_dir=cache_dir)
                else:
                    ds = load_dataset(ds_path, subject, split=split, cache_dir=cache_dir)
        else:
            ds = load_dataset(ds_path, subject, split=split, cache_dir=cache_dir)
    except Exception:
        return (-1, -1)

    s = 0
    c = 0
    try:
        col = column if hasattr(ds, "column_names") and column in ds.column_names else None
        if col is None:
            return (0, 0)
        for row in ds:
            val = row.get(col)
            if isinstance(val, str):
                t = val.strip()
                if t:
                    s += len(t)
                    c += 1
            # ignore non-string or empty
    except Exception:
        return (-1, -1)
    return (s, c)


def main(argv: List[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Print per-config (HF config), per-split counts from the dataset")
    p.add_argument("--subjects", default=",".join(KNOWN_SUBJECTS), help="Comma-separated HF config names; use 'auto' to discover from the repo")
    p.add_argument("--splits", default=",".join(KNOWN_SPLITS), help="Comma-separated splits (dev,val,test)")
    # Align with in-repo schema default; allow override via DS_PATH
    p.add_argument("--ds-path", default=os.environ.get("DS_PATH", "pikaybh/MMCE"), help="HF dataset repo id")
    p.add_argument("--source", choices=["schema", "dataset", "auto"], default=os.environ.get("STATS_SOURCE", "schema"), help="Where to get counts: schema (MMCE metadata), dataset (load from HF), or auto (try dataset then schema)")
    p.add_argument("--images", action="store_true", help="Count rows where 'image' is not null instead of total examples")
    p.add_argument("--options", action="store_true", help="Show average number of elements in en_options (or options) per row")
    p.add_argument("--qlen", action="store_true", help="Also print per-split totals and average number of rows per subject (quick length stats)")
    p.add_argument("--len-exp", action="store_true", help="Show average character length of en_explanation per subject/split")
    p.add_argument("--dimension", action="store_true", help="Aggregate rows by dimension instead of subject (e.g., Domain-specific Knowledge)")
    p.add_argument("--difficulty", action="store_true", help="For Domain-specific Knowledge only: count difficulty distribution by split")
    args = p.parse_args(argv)

    if args.source == "schema":
        # Pure schema path: avoid touching datasets APIs (no network, no generation)
        if args.subjects.strip().lower() == "auto":
            subjects = SUBJECTS_ORDER
        else:
            subjects = [s.strip() for s in args.subjects.split(",") if s.strip()]
    else:
        if args.subjects.strip().lower() == "auto":
            # Discover configs and filter to ones that actually expose any of the requested splits
            discovered = _get_configs(args.ds_path)
            requested_splits = [s.strip() for s in args.splits.split(",") if s.strip()]
            filtered: List[str] = []
            for cfg in discovered:
                splits_avail = _get_config_splits(args.ds_path, cfg)
                if any(sp in splits_avail for sp in requested_splits):
                    filtered.append(cfg)
            subjects = filtered if filtered else discovered
        else:
            subjects = [s.strip() for s in args.subjects.split(",") if s.strip()]
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]

    cache_dir = os.environ.get("LOCAL_DS_CACHE") or os.environ.get("DS_CACHE_PATH")

    counts: Dict[str, Dict[str, int]] = {}
    opt_sums: Dict[str, Dict[str, int]] = {}  # for --options
    opt_cnts: Dict[str, Dict[str, int]] = {}
    exp_sums: Dict[str, Dict[str, int]] = {}  # for --len-exp
    exp_cnts: Dict[str, Dict[str, int]] = {}
    for subj in subjects:
        counts[subj] = {}
        if args.options:
            opt_sums[subj] = {}
            opt_cnts[subj] = {}
        if args.len_exp:
            exp_sums[subj] = {}
            exp_cnts[subj] = {}
        for sp in splits:
            if args.options:
                s, c = _load_options_stats(args.ds_path, subj, sp, cache_dir)
                opt_sums[subj][sp] = max(0, s)
                opt_cnts[subj][sp] = max(0, c)
                n = 0
            elif args.len_exp:
                s, c = _load_textlen_stats(args.ds_path, subj, sp, cache_dir, column="en_explanation")
                exp_sums[subj][sp] = max(0, s)
                exp_cnts[subj][sp] = max(0, c)
                n = 0
            elif args.images:
                # Image-present counts require dataset access; try dataset regardless of source mode
                n = _load_image_count(args.ds_path, subj, sp, cache_dir)
            else:
                if args.source == "schema":
                    # Read straight from MMCE metadata
                    meta_counts = SCHEMA_COUNTS.get(subj)
                    if meta_counts is not None and sp in meta_counts:
                        n = int(meta_counts[sp])
                    else:
                        n = 0
                elif args.source == "dataset":
                    n = _load_count(args.ds_path, subj, sp, cache_dir, source=args.source)
                else:  # auto
                    n = _load_count(args.ds_path, subj, sp, cache_dir, source=args.source)
            if not (args.options or args.len_exp):
                counts[subj][sp] = n

    # Difficulty distribution mode (Domain-specific Knowledge)
    if args.difficulty:
        # Filter subjects to Domain-specific Knowledge
        dk_subjects = [s for s in subjects if SUBJECT_TO_DIM.get(s) == "Domain-specific Knowledge"]
        if not dk_subjects:
            dk_subjects = [
                s for s, d in SUBJECT_TO_DIM.items() if d == "Domain-specific Knowledge"
            ]
        # Build split -> difficulty -> count
        diff_counts_by_split: Dict[str, Dict[str, int]] = {sp: {k: 0 for k in DIFFICULTY_LEVELS} for sp in splits}
        for sp in splits:
            for subj in dk_subjects:
                dc = _load_split_difficulty_counts(args.ds_path, subj, sp, cache_dir)
                if dc is None:
                    continue
                for k in DIFFICULTY_LEVELS:
                    diff_counts_by_split[sp][k] += int(dc.get(k, 0))
        _print_difficulty_table(diff_counts_by_split, splits)
    elif args.options:
        if args.dimension:
            dim_sums, dim_cnts, dims = _group_sums_counts_by_dimension(opt_sums, opt_cnts, subjects, splits)
            _print_table_avg(dim_sums, dim_cnts, dims, splits)
        else:
            _print_table_avg(opt_sums, opt_cnts, subjects, splits)
    elif args.len_exp:
        if args.dimension:
            dim_sums, dim_cnts, dims = _group_sums_counts_by_dimension(exp_sums, exp_cnts, subjects, splits)
            _print_table_avg(dim_sums, dim_cnts, dims, splits)
        else:
            _print_table_avg(exp_sums, exp_cnts, subjects, splits)
    else:
        if args.dimension:
            dim_counts, dims = _group_counts_by_dimension(counts, subjects, splits)
            _print_table(dim_counts, dims, splits)
            if args.qlen:
                _print_split_summary(dim_counts, dims, splits)
        else:
            _print_table(counts, subjects, splits)
            if args.qlen:
                _print_split_summary(counts, subjects, splits)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
