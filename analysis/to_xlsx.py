"""
analysis/to_xlsx.py

Export the consolidated CSV to a formatted .xlsx workbook.

The CSV cannot be pasted into Excel directly: `actual_prompt` contains
embedded newlines, so a copy-paste splits one record across several rows.
Writing the workbook with a real xlsx library keeps every field in its own
cell.

Sheets
------
  All data       every row, frozen header, autofilter
  Predictions    per-prediction rows only -- the rows statistics can use
  Summaries      mean-only rows, with their source report
  By model       one line per run x model x role, for a quick comparison
  README         what the columns mean and which rows may be tested

Usage
-----
    python analysis/to_xlsx.py
    python analysis/to_xlsx.py --csv path/to.csv --out path/to.xlsx
"""

from __future__ import annotations

import argparse
import csv
import statistics as st
from collections import defaultdict
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

# The 17 agreed columns, then provenance. Keeping this order means a reader
# can delete everything after column Q and still have the team's schema.
TEAM_17 = [
    "model_name", "model_owner", "prompt_id", "actual_prompt",
    "input_to_model", "output_of_model", "latency_s", "batch", "batch_size",
    "faithfulness", "relevance", "specificity", "composite", "cosine_score",
    "rouge", "bertscore", "estimated_cost_usd",
]

HEADER_FILL = PatternFill("solid", fgColor="1F3864")
HEADER_FONT = Font(color="FFFFFF", bold=True)
SUMMARY_FILL = PatternFill("solid", fgColor="FFF2CC")

# Columns that are numeric when present. Written as numbers so Excel can sort
# and average them instead of treating them as text.
NUMERIC = {
    "latency_s", "batch_size", "faithfulness", "relevance", "specificity",
    "composite", "cosine_score", "rouge", "bertscore", "estimated_cost_usd",
    "n_predictions",
}

# Long free-text fields, capped so a single prompt does not make a column
# hundreds of characters wide.
WIDE = {"actual_prompt": 60, "input_to_model": 40, "output_of_model": 45,
        "notes": 50, "source_path": 42}


def coerce(col: str, value: str):
    """Numbers as numbers, everything else as text."""
    if value in ("", None):
        return None
    if col in NUMERIC:
        try:
            return float(value)
        except (TypeError, ValueError):
            return value
    return value


def write_sheet(ws, rows: list[dict], columns: list[str], shade_summary=False):
    ws.append(columns)
    for cell in ws[1]:
        cell.fill, cell.font = HEADER_FILL, HEADER_FONT
        cell.alignment = Alignment(vertical="center", wrap_text=True)

    for row in rows:
        ws.append([coerce(c, row.get(c, "")) for c in columns])
        if shade_summary and row.get("row_kind") == "summary":
            for cell in ws[ws.max_row]:
                cell.fill = SUMMARY_FILL

    ws.freeze_panes = "A2"
    if ws.max_row > 1:
        ws.auto_filter.ref = (
            f"A1:{get_column_letter(len(columns))}{ws.max_row}"
        )

    for i, col in enumerate(columns, start=1):
        longest = max(
            [len(col)] + [len(str(r.get(col, "") or "")) for r in rows[:400]]
        )
        ws.column_dimensions[get_column_letter(i)].width = min(
            WIDE.get(col, 24), max(10, longest + 2)
        )
    ws.row_dimensions[1].height = 30


def sheet_by_model(wb, rows: list[dict]):
    """One line per run x model x role, averaging the per-prediction rows."""
    ws = wb.create_sheet("By model")
    cols = ["run_id", "contributor", "row_kind", "split", "model_role",
            "model_name", "n_rows", "composite", "faithfulness", "relevance",
            "specificity", "cosine_score", "rouge", "bertscore", "latency_s"]
    ws.append(cols)
    for cell in ws[1]:
        cell.fill, cell.font = HEADER_FILL, HEADER_FONT

    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["run_id"], r.get("row_kind", "prediction"), r["split"],
                r["model_role"], r["model_name"], r.get("contributor", ""))
               ].append(r)

    def avg(sub, col):
        vals = []
        for r in sub:
            try:
                vals.append(float(r[col]))
            except (TypeError, ValueError, KeyError):
                pass
        return round(st.mean(vals), 4) if vals else None

    for key in sorted(groups):
        run, kind, split, role, model, contrib = key
        sub = groups[key]
        ws.append([run, contrib, kind, split, role, model, len(sub)]
                  + [avg(sub, c) for c in cols[7:]])
        if kind == "summary":
            for cell in ws[ws.max_row]:
                cell.fill = SUMMARY_FILL

    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(cols))}{ws.max_row}"
    for i, col in enumerate(cols, start=1):
        ws.column_dimensions[get_column_letter(i)].width = max(12, len(col) + 3)


def sheet_readme(wb, rows: list[dict]):
    ws = wb.create_sheet("README", 0)
    n_pred = sum(1 for r in rows if r.get("row_kind") != "summary")
    n_sum = len(rows) - n_pred
    runs = len({r["run_id"] for r in rows})
    fams = sorted({r["model_name"] for r in rows if r["model_role"] != "teacher"})

    lines = [
        ("Consolidated prediction data", True),
        ("", False),
        (f"{len(rows)} rows across {runs} runs and {len(fams)} student model families.", False),
        (f"  {n_pred} per-prediction rows  -- usable for statistics", False),
        (f"  {n_sum} summary rows (shaded)  -- MEANS ONLY, see below", False),
        ("", False),
        ("Sheets", True),
        ("  All data      every row", False),
        ("  Predictions   per-prediction rows only", False),
        ("  Summaries     mean-only rows, with the report each came from", False),
        ("  By model      one line per run x model x role", False),
        ("", False),
        ("Two kinds of row", True),
        ("  row_kind = prediction   one model's output for one cluster x prompt.", False),
        ("                          Supports averages, CIs and significance tests.", False),
        ("  row_kind = summary      a MEAN over a whole run, taken from a teammate's", False),
        ("                          report or summary file. Fine for reporting and", False),
        ("                          ranking, but a mean has no spread, so these rows", False),
        ("                          CANNOT support a CI, a p-value or a power", False),
        ("                          calculation. They are shaded yellow.", False),
        ("", False),
        ("Before comparing composites across runs", True),
        ("  composite averages three judge scores, but runs did not all use the", False),
        ("  same three. relevance_source says which:", False),
        ("    native        a real relevance score", False),
        ("    equivalence   an equivalence score (measured against a reference", False),
        ("                  label) standing in for relevance", False),
        ("  Runs also differ in judge model, test clusters and prompt protocol, so", False),
        ("  absolute composites are not strictly comparable across runs. The", False),
        ("  direction of change within a run is the sounder comparison.", False),
        ("", False),
        ("Other gaps", True),
        ("  input_to_model is empty: the eval exports do not keep the ticket text.", False),
        ("  Quality metrics are blank where a run's judge did not score that item.", False),
        ("  Blank means not measured -- never zero. Filter before averaging.", False),
        ("", False),
        ("Columns A-Q are the team's agreed 17. Everything after R is provenance:", False),
        ("run_id, cluster_id, split, model_role, relevance_source, contributor,", False),
        ("row_kind, n_predictions, source_path, notes.", False),
        ("", False),
        ("Regenerate: bash analysis/rebuild_all.sh && python analysis/to_xlsx.py", False),
    ]
    for text, bold in lines:
        ws.append([text])
        if bold:
            ws.cell(ws.max_row, 1).font = Font(bold=True, size=12)
    ws.column_dimensions["A"].width = 95


def main() -> int:
    p = argparse.ArgumentParser(description="Export the consolidated CSV to xlsx.")
    p.add_argument("--csv", type=Path,
                   default=Path("results/consolidated_predictions.csv"))
    p.add_argument("--out", type=Path,
                   default=Path("results/consolidated_predictions.xlsx"))
    args = p.parse_args()

    if not args.csv.exists():
        raise SystemExit(f"no such CSV: {args.csv}\nRun bash analysis/rebuild_all.sh first.")

    with args.csv.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise SystemExit("CSV is empty")

    # Team 17 first, then any remaining columns as provenance.
    present = list(rows[0].keys())
    columns = [c for c in TEAM_17 if c in present]
    columns += [c for c in present if c not in columns]

    wb = Workbook()
    wb.remove(wb.active)
    sheet_readme(wb, rows)
    write_sheet(wb.create_sheet("All data"), rows, columns, shade_summary=True)
    write_sheet(wb.create_sheet("Predictions"),
                [r for r in rows if r.get("row_kind") != "summary"], columns)
    write_sheet(wb.create_sheet("Summaries"),
                [r for r in rows if r.get("row_kind") == "summary"], columns)
    sheet_by_model(wb, rows)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(args.out)
    print(f"wrote {args.out} ({len(rows)} rows, {len(columns)} columns)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
