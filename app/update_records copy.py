import os
import json
import html
from datetime import datetime
from glob import glob

from schemas.kocem import LocaleType
from llms import llm_models


OUTPUT_PATH = os.getenv("OUTPUT_PATH", "output")

# First official public/API release dates. Evaluation dates are derived
# independently from the benchmark result artifacts.
MODEL_RELEASE_DATES = {
    "gpt-6-astra": "2026-09-03",
    "gpt-5.4": "2026-03-05",
    "gpt-5.2": "2025-12-11",
    "gpt-5.1": "2025-11-13",
    "gpt-5": "2025-08-07",
    "gpt-4.1": "2025-04-14",
    "claude-sonnet-4-0": "2025-05-22",
    "claude-opus-4-1": "2025-08-05",
    "gemini-2.5-pro": "2025-06-17",
    "gemini-2.5-flash": "2025-06-17",
    "gemini-3-pro-preview": "2025-11-18",
    "gpt-oss-20b": "2025-08-05",
    "gpt-oss-120b": "2025-08-05",
    "llama4-scout": "2025-04-05",
    "Llama-4-Scout-17B-16E": "2025-04-05",
    "llava-7b": "2024-01-30",
    "llava-13b": "2024-01-30",
    "liuhaotian/llava-v1.6-34b": "2024-01-30",
    "deepseek-vl2": "2024-12-13",
}

# Durable MMCE evaluation dates for existing benchmark records.  This avoids
# treating a later git checkout/file mtime as the original experiment date.
MODEL_EVALUATION_DATES = {
    "gpt-6-astra": "2026-09-09",
    "gpt-5.4": "2026-09-09",
    "gpt-5.2": "2026-09-09",
    "gpt-5.1": "2026-09-09",
    "gpt-5": "2025-08-26",
    "gpt-4.1": "2025-08-24",
    "claude-sonnet-4-0": "2025-08-31",
    "claude-opus-4-1": "2025-08-29",
    "gemini-2.5-pro": "2025-10-09",
    "gemini-2.5-flash": "2025-09-01",
    "gemini-3-pro-preview": "2026-01-12",
    "gpt-oss-20b": "2025-08-27",
    "gpt-oss-120b": "2025-08-26",
    "llama4-scout": "2025-08-28",
    "llava-7b": "2025-08-28",
    "llava-13b": "2025-08-28",
    "deepseek-vl2": "2025-09-08",
    "random_choice": "2025-09-28",
    "frequent_choice": "2025-09-28",
    "stratified_random_choice": "2025-09-28",
}


def _model_meta():
    """Yield tuples of (provider, display_name, stable_id, raw_params, is_open_source, input_types)."""
    for fam in llm_models:
        provider = getattr(fam, "provider", "")
        for m in getattr(fam, "models", []) or []:
            name = getattr(m, "name", "-")
            ver = getattr(m, "version", None)
            stable = getattr(ver, "stable", None) if ver else None
            size = getattr(m, "size", None)
            params = getattr(size, "parameters", None) if size else None
            modality = getattr(m, "modality", None)
            input_types = []
            if modality is not None:
                its = getattr(modality, "input_type", None)
                if isinstance(its, list):
                    input_types = its
                elif isinstance(its, str):
                    input_types = [its]
            pricing = getattr(m, "pricing", None)
            is_oss = False
            if isinstance(pricing, str) and pricing == "open-source":
                is_oss = True
            if provider in {"gpt-oss", "meta"}:
                is_oss = True
            yield provider, (name or stable or "-"), (stable or name or "-").split("/")[-1], params, is_oss, input_types


def _format_modality(input_types) -> str:
    """Simplified modality mapping:
    - Only ['text'] -> 'text-only'
    - If includes 'image' with 'text' (or any non-text) -> 'multimodal'
    - Fallback -> 'text-only'
    """
    if not input_types:
        return "text-only"
    try:
        kinds = {str(it).strip().lower() for it in input_types if str(it).strip()}
    except Exception:
        kinds = set()
    if kinds == {"text"}:
        return "text-only"
    if "image" in kinds and "text" in kinds:
        return "multimodal"
    # any non-text signal present -> treat as multimodal
    if len(kinds - {"text"}) > 0:
        return "multimodal"
    return "text-only"


def _humanize_number(n: float | int) -> str:
    """Format a number with suffix K/M/B/T with one decimal place.
    Uses thresholds 1e3, 1e6, 1e9, 1e12. Values < 1000 are returned with grouping.
    """
    try:
        v = float(n)
    except Exception:
        return "-"
    abs_v = abs(v)
    def _trim_unit(s: str) -> str:
        # Remove trailing .0 before unit suffix, e.g., 7.0M -> 7M
        if not s:
            return s
        if s[-1] in ("K", "M", "B", "T"):
            base = s[:-1]
            if base.endswith(".0"):
                return base[:-2] + s[-1]
        return s

    if abs_v >= 1_000_000_000_000:
        return _trim_unit(f"{v/1_000_000_000_000:.1f}T")
    if abs_v >= 1_000_000_000:
        return _trim_unit(f"{v/1_000_000_000:.1f}B")
    if abs_v >= 1_000_000:
        return _trim_unit(f"{v/1_000_000:.1f}M")
    if abs_v >= 1_000:
        return _trim_unit(f"{v/1_000:.1f}K")
    # under 1000, keep integer with grouping
    try:
        return f"{int(v):,}"
    except Exception:
        return f"{v:.0f}"


def _format_size(params) -> str:
    """Format size parameters into compact human-readable units.
    - int/float: use _humanize_number
    - dict/list/tuple/set: extract numeric values, format each and join with '/'
    - other/unknown: '-'
    """
    if params is None or params == "unknown":
        return "-"
    # single numeric
    if isinstance(params, (int, float)):
        return _humanize_number(params)
    # try numeric-like string
    if isinstance(params, str):
        s = params.replace(",", "").replace("_", "")
        if s.isdigit():
            return _humanize_number(int(s))
        return "-"
    # collection types
    values = None
    if isinstance(params, dict):
        values = params.values()
    elif isinstance(params, (list, tuple, set)):
        values = list(params)
    if values is not None:
        formatted = []
        seen = set()
        for val in values:
            try:
                if isinstance(val, str):
                    vv = float(val.replace(",", "").replace("_", ""))
                else:
                    vv = float(val)
                h = _humanize_number(vv)
                if h not in seen:
                    seen.add(h)
                    formatted.append((vv, h))
            except Exception:
                continue
        if not formatted:
            return "-"
        # sort ascending by numeric value and join
        formatted.sort(key=lambda x: x[0])
        return "/".join(h for _, h in formatted)
    # fallback
    return "-"


def _find_result_file(locale: str, task: str, model_id_last: str, split: str) -> str | None:
    # Results saved under: output/<task>/<locale>/<model_last>/<split>/<subset>/result.json
    base = os.path.join(OUTPUT_PATH, task, locale, model_id_last, split)
    # Pick all subsets and average later; here we just return the directory for scanning
    return base if os.path.isdir(base) else None


def _avg_score_in_dir(dir_path: str) -> tuple[float | None, str | None]:
    """Get split score under dir_path.
    Prefers aggregated result_*.json (with top-level 'acc').
    If not found, computes a weighted (micro) average over all per-subject
    result.json files using their 'num_example' counts when available.
    Falls back to simple mean only if counts are missing.
    Returns (score, latest_date_str).
    """
    if not dir_path or not os.path.isdir(dir_path):
        return None, None

    # 1) Prefer aggregated files like result_<model>_<split>.json
    agg_files = sorted(glob(os.path.join(dir_path, "result_*.json")), key=lambda p: os.path.getmtime(p))
    if agg_files:
        agg_path = agg_files[-1]  # latest
        try:
            with open(agg_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for k in ("acc", "accuracy", "overall", "score", "Overall", "Accuracy"):
                if k in data and isinstance(data[k], (int, float)):
                    ts = os.path.getmtime(agg_path)
                    return float(data[k]), datetime.fromtimestamp(ts).strftime("%Y-%m-%d")
        except Exception:
            pass

    # 2) Fallback: average per-subset result.json files
    # Prefer weighted (micro) average using 'num_example' if present
    scores = []
    weighted_sum = 0.0
    total_n = 0.0
    latest_ts = None
    latest_date = None
    for res_path in glob(os.path.join(dir_path, "*/result.json")):
        try:
            with open(res_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            # Accept common keys (include 'acc')
            val = None
            for k in ("acc", "accuracy", "overall", "score", "Overall", "Accuracy"):
                if k in data and isinstance(data[k], (int, float)):
                    val = float(data[k])
                    break
            if val is not None:
                scores.append(val)
                # Use weighted average when possible
                n = None
                for nk in ("num_example", "n", "count", "total"):
                    if nk in data and isinstance(data[nk], (int, float)):
                        try:
                            n = float(data[nk])
                        except Exception:
                            n = None
                        break
                if n is not None and n > 0:
                    weighted_sum += val * n
                    total_n += n
            # infer date from file mtime
            ts = os.path.getmtime(res_path)
            if latest_ts is None or ts > latest_ts:
                latest_ts = ts
                latest_date = datetime.fromtimestamp(ts).strftime("%Y-%m-%d")
        except Exception:
            continue
    if not scores:
        return None, latest_date
    if total_n > 0:
        return weighted_sum / total_n, latest_date
    # Fallback: simple (macro) mean
    return sum(scores) / len(scores), latest_date


def build_leaderboard(
    locale: LocaleType = "en",
    task: str = "mcqa",
) -> str:
    """Create leaderboard JSON at output/data/{locale}_{task}_{YYYY-MM-DD}.json.

    Columns: Name, Size, Released, Evaluated, Overall, Val, Test, License (open-source|proprietary)
    Overall = average of Val and Test (dev/extra excluded)
    Sorted by Val desc
    """
    rows = []
    for provider, name, stable_last, params, is_oss, input_types in _model_meta():
        val_dir = _find_result_file(locale, task, stable_last, "val")
        test_dir = _find_result_file(locale, task, stable_last, "test")
        val_avg, val_date = _avg_score_in_dir(val_dir)
        test_avg, test_date = _avg_score_in_dir(test_dir)
        # Evaluation date comes from the latest val/test result artifact.
        dates = [d for d in (val_date, test_date) if d]
        artifact_date = max(dates) if dates else datetime.now().strftime("%Y-%m-%d")
        evaluated_str = MODEL_EVALUATION_DATES.get(stable_last, artifact_date)
        released_str = MODEL_RELEASE_DATES.get(stable_last)
        overall = None
        if val_avg is not None and test_avg is not None:
            overall = (val_avg + test_avg) / 2
        elif val_avg is not None:
            overall = val_avg
        elif test_avg is not None:
            overall = test_avg
        def fmt(v):
            if isinstance(v, (int, float)):
                # promote to percentage if appears as 0-1
                pct = v * 100 if 0 <= v <= 1 else v
                r = round(pct, 1)
                # drop trailing .0
                if isinstance(r, float) and r.is_integer():
                    return int(r)
                return r
            return "-"

        modality_label = _format_modality(input_types)
        license_label = "open-source" if is_oss else "proprietary"
        if provider == "baseline":
            modality_label = "None"
            license_label = "-"

        row = {
            "Name": name,
            "Size": _format_size(params),
            "Released": released_str,
            "Evaluated": evaluated_str,
            "Modality": modality_label,
            "Overall": fmt(overall),
            "Val": fmt(val_avg),
            "Test": fmt(test_avg),
            "License": license_label,
        }
        # Skip entries with no scores at all
        if row["Overall"] == row["Val"] == row["Test"] == "-":
            continue
        rows.append(row)

    # sort by Val desc (missing treated as -inf)
    def _key(r):
        v = r.get("Val")
        try:
            return float(v)
        except Exception:
            return float("-inf")
    rows.sort(key=_key, reverse=True)

    # ensure output dir
    out_dir = os.path.join(OUTPUT_PATH, "data")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{locale}_{task}_{datetime.now().strftime('%Y-%m-%d')}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    return out_path


def _get_latest_json_file(out_dir: str, locale: str, task: str) -> str | None:
    """Find the latest JSON file matching {locale}_{task}_*.json in out_dir."""
    pattern = os.path.join(out_dir, f"{locale}_{task}_*.json")
    files = glob(pattern)
    if not files:
        return None
    # pick latest by filename date part
    def _extract_date(f):
        base = os.path.basename(f)
        parts = base.split("_")
        if len(parts) < 3:
            return None
        date_part = parts[-1].rsplit(".", 1)[0]
        try:
            return datetime.strptime(date_part, "%Y-%m-%d")
        except Exception:
            return None
    files_with_dates = [(f, _extract_date(f)) for f in files]
    files_with_dates = [(f, d) for f, d in files_with_dates if d is not None]
    if not files_with_dates:
        return None
    files_with_dates.sort(key=lambda x: x[1], reverse=True)
    return files_with_dates[0][0]


def build_html_from_json(json_path: str = "", out_dir: str = "docs", out_file: str = "index.html") -> str:
    """Render a leaderboard JSON file into a static HTML page using Tailwind (CDN).

    Notes:
    - Uses Tailwind CDN and dark mode via `html.dark` class.
    - Clean, utility-first layout; doesn't attempt to replicate previous custom CSS design.
    - Score columns ordered as Overall, Val, Test with 1st (bold) and 2nd (underline) highlights.
    """
    import html as _html

    # Default to latest en/mcqa JSON if not provided
    if not json_path:
        latest = _get_latest_json_file(os.path.join(OUTPUT_PATH, "data"), "en", "mcqa")
        if not latest:
            raise FileNotFoundError("No leaderboard JSON found in output/data. Run build_leaderboard first.")
        json_path = latest

    # Load rows
    with open(json_path, "r", encoding="utf-8") as f:
        rows = json.load(f)
    if not isinstance(rows, list):
        raise ValueError("Leaderboard JSON must be a list of objects")

    # Determine columns (prefer custom order with scores: Overall, Val, Test)
    preferred = ["Name", "Size", "Released", "Evaluated", "Modality", "Overall", "Val", "Test", "License"]
    keys = set()
    for r in rows:
        if isinstance(r, dict):
            keys.update(r.keys())
    columns = [k for k in preferred if k in keys] + [k for k in sorted(keys) if k not in preferred]

    # Collect top1/top2 per score column for highlighting
    score_cols = [c for c in ["Overall", "Val", "Test"] if c in keys]
    top_values: dict[str, tuple[float | None, float | None]] = {}
    for col in score_cols:
        vals = []
        for r in rows:
            v = r.get(col)
            if isinstance(v, (int, float)):
                vals.append(float(v))
        if not vals:
            top_values[col] = (None, None)
        else:
            vals_sorted = sorted(vals, reverse=True)
            top1 = vals_sorted[0]
            top2 = None
            # find next strictly smaller value for second place, if any
            for vv in vals_sorted[1:]:
                if vv < top1 - 1e-9:
                    top2 = vv
                    break
            top_values[col] = (top1, top2)

    # Cell formatter -> returns inner HTML only (Tailwind classes applied by TD)
    def fmt_cell(col: str, val):
        if col == "License":
            s = str(val)
            if s == "-":
                # Plain text for baseline/no-license entries
                return _html.escape(s)
            if s == "open-source":
                return (
                    "<span class=\"inline-flex items-center rounded-full px-2 py-0.5 text-xs font-medium "
                    "ring-1 ring-inset text-emerald-700 bg-emerald-50 ring-emerald-200 "
                    "dark:text-emerald-200 dark:bg-emerald-800/30 dark:ring-emerald-600/40\">"
                    + _html.escape(s) + "</span>"
                )
            # proprietary (or any other non '-' non open-source)
            return (
                "<span class=\"inline-flex items-center rounded-full px-2 py-0.5 text-xs font-medium "
                "ring-1 ring-inset text-violet-700 bg-violet-50 ring-violet-200 "
                "dark:text-violet-200 dark:bg-violet-800/30 dark:ring-violet-600/40\">"
                + _html.escape(s) + "</span>"
            )
        if col in score_cols and isinstance(val, (int, float)):
            v = float(val)
            label = int(v) if float(v).is_integer() else round(v, 1)
            return f"{label}%"
        if isinstance(val, (int, float)):
            if isinstance(val, float) and val.is_integer():
                val = int(val)
            return _html.escape(str(val))
        return _html.escape("-" if val is None else str(val))

    # Compose HTML
    title = "MMCE Leaderboard"
    subtitle = os.path.basename(json_path)
    updated = datetime.fromtimestamp(os.path.getmtime(json_path)).strftime("%Y-%m-%d %H:%M:%S")
    ths = []
    for col in columns:
        align = "text-left" if col == "Name" else "text-center"
        ths.append(
            f"<th scope=\"col\" class=\"px-4 py-2.5 {align} text-xs font-semibold uppercase tracking-wide "
            f"text-slate-500 dark:text-slate-300 bg-slate-100 dark:bg-slate-800\">{_html.escape(col)}</th>"
        )
    thead = "".join(ths)

    # Build body rows with highlighting
    trs = []
    for r in rows:
        if not isinstance(r, dict):
            continue
        tds = []
        for col in columns:
            raw = r.get(col, "-")
            classes = ["px-4", "py-3", "align-middle"]
            # alignment: center for all except Name
            if col == "Name":
                # allow the column to shrink, and truncate content by characters via inner wrapper
                classes += ["text-left", "w-0"]
            else:
                classes.append("text-center")
                # readable text in both themes (dark slightly dimmer)
                classes += ["text-slate-700", "dark:text-slate-300"]
            # numeric formatting
            if col in score_cols or isinstance(raw, (int, float)):
                classes += ["tabular-nums", "whitespace-nowrap"]
            # rank highlight for scores
            if col in score_cols and isinstance(raw, (int, float)):
                t1, t2 = top_values.get(col, (None, None))
                rv = float(raw)
                if t1 is not None and abs(rv - t1) < 1e-9:
                    classes.append("font-extrabold")
                elif t2 is not None and abs(rv - t2) < 1e-9:
                    classes += ["underline", "underline-offset-2", "decoration-slate-400", "dark:decoration-slate-500"]
            if col == "Name":
                classes += ["font-semibold", "text-slate-900", "dark:text-slate-300"]
            class_attr = f" class=\"{' '.join(classes)}\""
            if col == "Name":
                # show full name by wrapping text (no truncation or ellipsis)
                content = fmt_cell(col, raw)
                tds.append(f"<td{class_attr}><div class=\"whitespace-normal break-words\">{content}</div></td>")
            else:
                tds.append(f"<td{class_attr}>{fmt_cell(col, raw)}</td>")
        trs.append(
            "<tr class=\"kocem-row bg-white dark:bg-slate-800 hover:bg-slate-50 dark:hover:bg-slate-700/60\">"
            + "".join(tds) + "</tr>"
        )

    legend = (
        "<p class=\"text-sm text-slate-500 dark:text-slate-400\">"
        "Scoring: columns ordered as <b>Overall</b>, Val, Test. Per column, <span class=\"font-extrabold\">1st is bold</span>, "
        "<span class=\"underline underline-offset-2 decoration-slate-400 dark:decoration-slate-500\">2nd is underlined</span>."
        "</p>"
    )

    html_doc = (
        "<!doctype html>\n"
        "<html lang=\"en\" class=\"h-full bg-slate-50 dark:bg-slate-900\">\n"
        "<head>\n"
        "  <meta charset=\"utf-8\" />\n"
        "  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\" />\n"
        "  <title>" + _html.escape(title) + "</title>\n"
        "  <meta name=\"robots\" content=\"noindex\" />\n"
        "  <link rel=\"icon\" href=\"data:,\" />\n"
        "  <meta name=\"color-scheme\" content=\"light dark\" />\n"
    "  <script>tailwind=window.tailwind||{}; tailwind.config={ darkMode: 'class' };</script>\n"
    "  <script>(function(){try{const s=localStorage.getItem('kocem-theme');const m=window.matchMedia('(prefers-color-scheme: dark)').matches; if(s==='dark'||(!s&&m)){document.documentElement.classList.add('dark');document.documentElement.setAttribute('data-theme','dark');}else{document.documentElement.removeAttribute('data-theme');}}catch(e){}})();</script>\n"
    "  <script src=\"https://cdn.tailwindcss.com\"></script>\n"
        "  <link href=\"https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@24,400,0,0\" rel=\"stylesheet\">\n"
        "  <style>\n"
        "    /* Hard-coded dark theme fallback when data-theme=dark, independent of Tailwind */\n"
        "    html[data-theme=dark] body{background-color:#0f172a !important;color:#e2e8f0 !important;}\n"
        "    html[data-theme=dark] .kocem-surface{background-color:#0b1220 !important;}\n"
        "    html[data-theme=dark] th{background-color:#1f2937 !important;color:#d1d5db !important;}\n"
    "    html[data-theme=dark] td{color:#cbd5e1 !important;}\n"
    "    html[data-theme=dark] .kocem-row{background-color:#1f2937 !important;}\n"
    "    html[data-theme=dark] .kocem-row:hover{background-color:#334155 !important;}\n"
        "    html[data-theme=dark] .kocem-border{--tw-ring-color:#334155 !important;border-color:#334155 !important;}\n"
        "  </style>\n"
        "</head>\n"
        "<body class=\"h-full text-slate-900 dark:text-slate-100 antialiased\">\n"
        "  <div class=\"mx-auto max-w-7xl px-4 sm:px-6 lg:px-8 py-8\">\n"
        "    <div class=\"flex items-center justify-between gap-4 mb-2\">\n"
        "      <h1 class=\"text-2xl font-bold tracking-tight\">" + _html.escape(title) + "</h1>\n"
    "      <button id=\"themeToggle\" type=\"button\" aria-label=\"Toggle dark mode\" aria-pressed=\"false\" title=\"Toggle dark mode\" "
    "class=\"inline-flex items-center justify-center rounded-full h-10 w-10 bg-white dark:bg-slate-800 text-slate-700 dark:text-slate-200 "
    "ring-1 ring-slate-200 dark:ring-slate-700 shadow-sm hover:bg-slate-50 dark:hover:bg-slate-800/80 transition\">\n"
    "        <span class=\"material-symbols-rounded\" id=\"themeIcon\">dark_mode</span>\n"
    "      </button>\n"
        "    </div>\n"
        "    <p class=\"text-sm text-slate-600 dark:text-slate-400 mb-4\">Source: " + _html.escape(subtitle) + " · Updated: " + _html.escape(updated) + "</p>\n"
        f"    {legend}\n"
    "    <div class=\"kocem-surface kocem-border mt-4 rounded-xl ring-1 ring-slate-200 dark:ring-slate-700 shadow-sm bg-white overflow-x-auto md:overflow-hidden\">\n"
    "      <table class=\"w-full min-w-[960px] table-fixed divide-y divide-slate-200 dark:divide-slate-700\">\n"
    "        <thead><tr>" + thead + "</tr></thead>\n"
    "        <tbody class=\"divide-y divide-slate-100 dark:divide-slate-800\">\n"
        "          " + "".join(trs) + "\n"
        "        </tbody>\n"
        "      </table>\n"
        "    </div>\n"
        "  </div>\n"
    "  <script>(function(){\n"
    "    const root=document.documentElement;\n"
    "    const btn=document.getElementById('themeToggle');\n"
    "    const icon=document.getElementById('themeIcon');\n"
    "    const saved=localStorage.getItem('kocem-theme');\n"
    "    const prefersDark=window.matchMedia('(prefers-color-scheme: dark)').matches;\n"
    "    function apply(t){\n"
    "      if(t==='dark'){ root.classList.add('dark'); root.setAttribute('data-theme','dark'); if(btn) btn.setAttribute('aria-pressed','true'); if(icon) icon.textContent='light_mode'; }\n"
    "      else { root.classList.remove('dark'); root.removeAttribute('data-theme'); if(btn) btn.setAttribute('aria-pressed','false'); if(icon) icon.textContent='dark_mode'; }\n"
    "      try{ localStorage.setItem('kocem-theme', t); }catch(e){}\n"
    "    }\n"
    "    apply(saved || (prefersDark ? 'dark' : 'light'));\n"
    "    if(btn){ btn.addEventListener('click',()=>{ const isDark=root.classList.contains('dark'); apply(isDark ? 'light' : 'dark'); }); }\n"
    "  })();</script>\n"
        "</body>\n"
        "</html>\n"
    )

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, out_file)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html_doc)
    return out_path


__all__ = ["build_leaderboard", "build_html_from_json"]  # keep export list updated