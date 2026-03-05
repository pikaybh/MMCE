"""Generate readable (Markdown / plain) summary tables from difficulty_distribution outputs.

Reads the CSV artifacts produced by `difficulty_distribution.py` and prints:
 1. Model split summary table (weighted & macro accuracy)
 2. Difficulty pivot (split, difficulty vs models)
 3. Subject accuracy pivot (optional, truncated)
 4. Model split difficulty table (long form)

Usage:
  python -m app.report_tables --dir output/analysis --format markdown

Options:
  --dir     Directory containing CSV outputs
  --format  one of: markdown, plain
  --max-subject-rows N   Limit rows of subject pivot preview (default 15)

No external dependencies (only stdlib). If a file is missing, it is skipped.
"""

from __future__ import annotations

import argparse, csv
from pathlib import Path
from typing import List, Optional


def read_csv(path: Path):
    if not path.is_file():
        return []
    with path.open() as f:
        rd = csv.reader(f)
        rows = list(rd)
    return rows


def format_table(rows: List[List[str]], style: str) -> str:
    if not rows:
        return "(no data)"
    if style == "plain":
        widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
        lines = []
        for ri, r in enumerate(rows):
            line = " | ".join(c.ljust(widths[i]) for i, c in enumerate(r))
            lines.append(line)
            if ri == 0:
                lines.append("-+-".join('-'*w for w in widths))
        return "\n".join(lines)
    # markdown
    header, *body = rows
    widths = [max(len(row[i]) for row in rows) for i in range(len(header))]
    def fmt_row(row):
        return "| " + " | ".join(row[i].ljust(widths[i]) for i in range(len(row))) + " |"
    md = [fmt_row(header)]
    md.append("| " + " | ".join('-'*widths[i] for i in range(len(header))) + " |")
    for r in body:
        md.append(fmt_row(r))
    return "\n".join(md)


def maybe_truncate(rows: List[List[str]], max_rows: int) -> List[List[str]]:
    if len(rows) <= max_rows + 1:
        return rows
    header = rows[0]
    body = rows[1:max_rows+1]
    ellipsis = ["…" for _ in header]
    ellipsis[0] = f"(+{len(rows)-1-max_rows} more)"
    return [header] + body + [ellipsis]


def build_argparser():
    p = argparse.ArgumentParser(description="Render tables from analysis CSV outputs.")
    p.add_argument("--dir", default="output/analysis", help="Directory containing CSV outputs")
    p.add_argument("--format", choices=["markdown", "plain"], default="markdown")
    p.add_argument("--max-subject-rows", type=int, default=15, help="Limit subject pivot preview rows")
    p.add_argument("--emit-html-difficulty", action="store_true", help="Also emit HTML table (Overall, Easy, Medium, Hard %) using model_split_difficulty_wide.csv if available")
    p.add_argument("--html-output", default=None, help="Path to write HTML file (default: <dir>/difficulty_summary.html)")
    p.add_argument("--splits", nargs="*", default=None, help="Optional split names to include for HTML difficulty table (default: all present). If multiple, tables are stacked.")
    p.add_argument("--split-heading-format", default="Split: {split}", help="Format string for per-split heading (use {split} placeholder). Empty string to omit heading. Default: 'Split: {split}'")
    p.add_argument("--hide-split-heading", action="store_true", help="If set, suppress split heading entirely (overrides --split-heading-format).")
    p.add_argument("--html-one-table", action="store_true", help="If set with --emit-html-difficulty, produce a single consolidated table containing all splits instead of one table per split.")
    return p


def _read_model_split_difficulty_wide(base: Path):
    wide = base / "model_split_difficulty_wide.csv"
    if not wide.is_file():
        return []
    with wide.open() as f:
        r = csv.DictReader(f)
        rows = list(r)
    return rows


def _read_model_split_summary(base: Path):
    path = base / "model_split_summary.csv"
    if not path.is_file():
        return {}
    with path.open() as f:
        r = csv.DictReader(f)
        # key by (model, split)
        data = {(row["model"], row["split"]): row for row in r}
    return data


def _build_html_difficulty_table(
    rows: List[dict], 
    base: Path, 
    splits_filter: Optional[List[str]], 
    heading_format: str, 
    hide_heading: bool, 
    one_table: bool
) -> str:
    if not rows:
        return "<!-- no data -->"
    required = ["model", "split", "weighted_accuracy", "Easy_acc", "Medium_acc", "Hard_acc"]
    for req in required:
        if any(req not in r for r in rows):
            return "<!-- missing required columns for HTML difficulty table -->"

    summary = _read_model_split_summary(base)

    # collect splits present
    present_splits = []
    seen = set()
    for r in rows:
        sp = r.get("split", "")
        if sp not in seen:
            present_splits.append(sp)
            seen.add(sp)

    warning_comment = ""
    if splits_filter:
        target_splits = [s for s in splits_filter if s in seen]
        if not target_splits:
            # fallback: use all present splits but note mismatch
            target_splits = present_splits
            warning_comment = f"<!-- requested splits {splits_filter} not found; showing available: {', '.join(present_splits)} -->\n"
    else:
        target_splits = present_splits

    def build_for_split(split: str) -> str:
        processed = []
        for r in rows:
            if r.get("split") != split:
                continue
            try:
                model = r["model"]
                overall_micro = float(r["weighted_accuracy"])
                macro = None
                key = (model, split)
                if key in summary and summary[key].get("macro_accuracy"):
                    try:
                        macro = float(summary[key]["macro_accuracy"])
                    except Exception:
                        macro = None
                processed.append({
                    "model": model,
                    "micro": overall_micro,
                    "macro": macro,
                    "Easy": float(r.get("Easy_acc", "nan")),
                    "Medium": float(r.get("Medium_acc", "nan")),
                    "Hard": float(r.get("Hard_acc", "nan")),
                    "split": split,
                })
            except Exception:
                continue
        if not processed:
            return f"<!-- no data for split {split} -->"
        processed.sort(key=lambda x: x["micro"], reverse=True)
        def fmt(p: float) -> str:
            if p is None or p != p:
                return ""
            return f"{p*100:.1f}"
        heading_html = []
        if not hide_heading and heading_format:
            safe_heading = heading_format.replace('{split}', split)
            heading_html.append(f'<h3 style="margin:16px 0 4px;">{safe_heading}</h3>')
        html_lines = heading_html + [
            '<table border="1" cellspacing="0" cellpadding="6" style="border-collapse:collapse;font-family:Arial,Helvetica,sans-serif;font-size:14px;text-align:center;">',
            '  <thead style="background:#f2f2f2;">',
            '    <tr><th>Model</th><th>Overall Micro (%)</th><th>Overall Macro (%)</th><th>Easy (%)</th><th>Medium (%)</th><th>Hard (%)</th></tr>',
            '  </thead>',
            '  <tbody>'
        ]
        for r in processed:
            html_lines.append(
                f"    <tr><td>{r['model']}</td><td>{fmt(r['micro'])}</td><td>{fmt(r['macro'])}</td><td>{fmt(r['Easy'])}</td><td>{fmt(r['Medium'])}</td><td>{fmt(r['Hard'])}</td></tr>"
            )
        html_lines.append('  </tbody>')
        html_lines.append('</table>')
        return "\n".join(html_lines)

    if one_table:
        # Build a consolidated table across all target splits
        consolidated = []
        split_order_index = {s: i for i, s in enumerate(target_splits)}
        for s in target_splits:
            # reuse build_for_split logic but we already have code above; reprocess to gather processed rows
            for r in rows:
                if r.get("split") != s:
                    continue
                try:
                    model = r["model"]
                    overall_micro = float(r["weighted_accuracy"])
                    macro = None
                    key = (model, s)
                    if key in summary and summary[key].get("macro_accuracy"):
                        try:
                            macro = float(summary[key]["macro_accuracy"])
                        except Exception:
                            macro = None
                    consolidated.append({
                        "model": model,
                        "split": s,
                        "micro": overall_micro,
                        "macro": macro,
                        "Easy": float(r.get("Easy_acc", "nan")),
                        "Medium": float(r.get("Medium_acc", "nan")),
                        "Hard": float(r.get("Hard_acc", "nan")),
                    })
                except Exception:
                    continue
        if not consolidated:
            return warning_comment + "<!-- no data for consolidated table -->"
        # Sort primarily by split order then micro desc within split
        consolidated.sort(key=lambda x: (split_order_index.get(x['split'], 999), -x['micro']))
        def fmt(p: float) -> str:
            if p is None or p != p:
                return ""
            return f"{p*100:.1f}"
        heading_html = []
        if not hide_heading and heading_format and len(target_splits) > 1:
            # Provide a single heading summarizing splits
            joined = ', '.join(target_splits)
            heading_html.append(f'<h3 style="margin:16px 0 4px;">All Splits: {joined}</h3>')
        html_lines = heading_html + [
            '<table border="1" cellspacing="0" cellpadding="6" style="border-collapse:collapse;font-family:Arial,Helvetica,sans-serif;font-size:14px;text-align:center;">',
            '  <thead style="background:#f2f2f2;">',
            '    <tr><th>Model</th><th>Split</th><th>Overall Micro (%)</th><th>Overall Macro (%)</th><th>Easy (%)</th><th>Medium (%)</th><th>Hard (%)</th></tr>',
            '  </thead>',
            '  <tbody>'
        ]
        for r in consolidated:
            html_lines.append(
                f"    <tr><td>{r['model']}</td><td>{r['split']}</td><td>{fmt(r['micro'])}</td><td>{fmt(r['macro'])}</td><td>{fmt(r['Easy'])}</td><td>{fmt(r['Medium'])}</td><td>{fmt(r['Hard'])}</td></tr>"
            )
        html_lines.append('  </tbody>')
        html_lines.append('</table>')
        return warning_comment + "\n".join(html_lines)

    return warning_comment + "\n\n".join(build_for_split(s) for s in target_splits)


def main(argv=None):
    args = build_argparser().parse_args(argv)
    base = Path(args.dir)

    files = {
        "model_split_summary": base / "model_split_summary.csv",
        "difficulty_pivot": base / "difficulty_pivot.csv",
        "subject_accuracy_pivot": base / "subject_accuracy_pivot.csv",
        "model_split_difficulty": base / "model_split_difficulty.csv",
    }

    sections = []

    # HTML difficulty table (do early so pipe/head doesn't kill before write)
    if args.emit_html_difficulty:
        rows_wide = _read_model_split_difficulty_wide(base)
        missing_split = False
        if args.splits:
            wide_splits = {r.get('split','') for r in rows_wide}
            if not any(s in wide_splits for s in args.splits):
                long_path = base / 'model_split_difficulty.csv'
                if long_path.is_file():
                    with long_path.open() as f:
                        r = csv.DictReader(f)
                        tmp = {}
                        for row in r:
                            ms = (row['model'], row['split'])
                            tmp.setdefault(ms, {'model': row['model'], 'split': row['split'],
                                                'Easy_n':0,'Easy_correct':0,'Easy_acc':'',
                                                'Medium_n':0,'Medium_correct':0,'Medium_acc':'',
                                                'Hard_n':0,'Hard_correct':0,'Hard_acc':'',
                                                'total_n':0,'total_correct':0,'weighted_accuracy':''})
                            diff = row['difficulty']
                            n = int(row['n'])
                            c = int(row['correct'])
                            tmp[ms][f'{diff}_n'] = n
                            tmp[ms][f'{diff}_correct'] = c
                            tmp[ms][f'{diff}_acc'] = row['accuracy']
                            tmp[ms]['total_n'] += n
                            tmp[ms]['total_correct'] += c
                        rows_wide = []
                        for (model, split), rec in tmp.items():
                            if rec['total_n']:
                                rec['weighted_accuracy'] = f"{rec['total_correct']/rec['total_n']:.6f}"
                            rows_wide.append({
                                'model': rec['model'], 'split': rec['split'],
                                'total_n': rec['total_n'], 'total_correct': rec['total_correct'],
                                'weighted_accuracy': rec['weighted_accuracy'],
                                'Easy_n': rec['Easy_n'], 'Easy_correct': rec['Easy_correct'], 'Easy_acc': rec['Easy_acc'],
                                'Medium_n': rec['Medium_n'], 'Medium_correct': rec['Medium_correct'], 'Medium_acc': rec['Medium_acc'],
                                'Hard_n': rec['Hard_n'], 'Hard_correct': rec['Hard_correct'], 'Hard_acc': rec['Hard_acc'],
                            })
                else:
                    missing_split = True
        html = _build_html_difficulty_table(rows_wide, base, args.splits, args.split_heading_format, args.hide_split_heading, args.html_one_table)
        html_path = Path(args.html_output) if args.html_output else (base / "difficulty_summary.html")
        try:
            html_path.write_text(html, encoding="utf-8")
            if missing_split:
                print(f"[WARN] Requested splits {args.splits} not found; wrote fallback HTML from long form => {html_path}")
            else:
                print(f"[HTML] Wrote difficulty summary => {html_path}")
        except Exception as e:
            print(f"Failed to write HTML difficulty table: {e}")

    # 1. Model split summary
    rows = read_csv(files["model_split_summary"])
    if rows:
        # Sort by weighted_accuracy (micro) desc if column present
        header = rows[0]
        if "weighted_accuracy" in header:
            idx = header.index("weighted_accuracy")
            body = rows[1:]
            def parse_val(r):
                try:
                    return float(r[idx]) if r[idx] != '' else float('-inf')
                except Exception:
                    return float('-inf')
            body.sort(key=parse_val, reverse=True)
            rows = [header] + body
        sections.append("# Model / Split Summary (sorted by micro desc)")
        sections.append(format_table(rows, args.format))

    # 2. Difficulty pivot
    rows = read_csv(files["difficulty_pivot"])
    if rows:
        sections.append("# Difficulty Pivot (micro accuracy)")
        sections.append(format_table(rows, args.format))

    # 3. Subject accuracy pivot (preview)
    rows = read_csv(files["subject_accuracy_pivot"])
    if rows:
        preview = maybe_truncate(rows, args.max_subject_rows)
        sections.append("# Subject Accuracy Pivot (preview)")
        sections.append(format_table(preview, args.format))

    # 4. Model split difficulty long form
    rows = read_csv(files["model_split_difficulty"])
    if rows:
        sections.append("# Model / Split / Difficulty")
        sections.append(format_table(rows, args.format))

    output = "\n\n".join(sections) if sections else "No tables generated (files missing?)."
    try:
        print(output)
    except BrokenPipeError:  # if user pipes to head
        pass


if __name__ == "__main__":  # pragma: no cover
    main()
