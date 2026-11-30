"""
analysis/import_summaries.py

Import summary-level (mean-only) results into the consolidated CSV.

`consolidate.py` and `adapt_teammate_csv.py` both need per-prediction rows.
Several runs in this project only ever committed aggregate means
(`judge_summary.csv`, `metrics_summary.csv`, `final_metrics.json`), and those
runs would otherwise be invisible in the team's data.

This script writes one row per (run, split, model role) carrying the MEANS,
tagged so they can never be mistaken for per-prediction data:

  * `row_kind`   = "summary"   (per-prediction rows are "prediction")
  * `n_predictions` = how many predictions the mean was computed over, where
                      the source records it, else blank

**These rows are means, not observations.** They are correct for reporting a
model's average score and for ranking models. They CANNOT support a
confidence interval, a significance test or a bootstrap: a mean has no
spread. `cross_model.py` excludes them from every paired test for that
reason.

Sources are declared in SOURCES below, one entry per run, so adding a run is
a data edit rather than a code change.

Usage
-----
    python analysis/import_summaries.py --merge-into results/consolidated_predictions.csv
    python analysis/import_summaries.py --list     # show what would be imported
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from consolidate import HEADER, merge_into_shared, resolve_owner  # noqa: E402

# Extra provenance columns for summary rows. Appended to the canonical header
# so a strict 17-column export still works.
EXTRA = ["row_kind", "n_predictions", "source_path", "notes"]
FULL_HEADER = HEADER + EXTRA

# ── Declared sources ─────────────────────────────────────────────────────────
# kind:
#   "pipeline_summary" -- judge_summary.csv + metrics_summary.csv + business_eval.csv
#                         from a standard pipeline run (wide, one row per split/model)
#   "final_metrics"    -- a hand-rolled final_metrics.json with baseline/finetuned means
#   "reported"         -- figures transcribed from a teammate's markdown report,
#                         where no machine-readable file was ever committed.
#                         Each entry records the file and heading it came from
#                         so any number can be traced back and re-checked.
SOURCES = [
    {
        "kind": "pipeline_summary",
        "branch": "origin/btt_setup_hn",
        "dir": "experiments/20260913_2207_Phi-3.5-mini-instruct_ep3",
        "run_id": "phi35_mini_ep3",
        "contributor": "HN",
        "model": "microsoft/Phi-3.5-mini-instruct",
        "teacher": "claude-haiku-4-5",
        "notes": "judge_mode=reference (equivalence, not relevance)",
    },
    {
        "kind": "pipeline_summary",
        "branch": "origin/btt_setup_hn",
        "dir": "experiments/phi_optimization/experiment_A",
        "run_id": "phi35_optimization_A",
        "contributor": "HN",
        "model": "microsoft/Phi-3.5-mini-instruct",
        "teacher": "claude-haiku-4-5",
        "notes": "validation split only; no test-split scores recorded",
    },
    {
        "kind": "final_metrics",
        "branch": "origin/btt_dk",
        "path": "experiments/mistral7b/final_metrics.json",
        "run_id": "mistral7b_pilot",
        "contributor": "DK",
        "model": "mistralai/Mistral-7B-Instruct-v0.3",
        "split": "test",
        "n_predictions": 20,
        "notes": "baseline outscored fine-tuned; judge scale/rubric not recorded",
    },
    # ── Transcribed from markdown reports ────────────────────────────────
    # These runs never committed a metrics file. The numbers below are copied
    # from the team reports named in source_path; nothing is inferred. Where a
    # report gives only a composite, the three judge dimensions stay blank
    # rather than being back-filled.
    {
        "kind": "reported",
        "run_id": "gemma3_4b_smoke_ep3",
        "contributor": "Team (via Hari)",
        "model": "google/gemma-3-4b-it",
        "split": "test",
        "n_predictions": 20,
        "source": "origin/btt_setup_hn:team_slmfinetune_results.md#1",
        "notes": "497 tickets, 21 clusters, 3 epochs, T4. Judge composite "
                 "from report; dimensions as reported.",
        "metrics": {
            "baseline": {"composite": 3.68, "relevance": 3.30,
                         "faithfulness": 4.20, "specificity": 3.55,
                         "cosine_score": 0.8041, "rouge": 0.5046},
            "finetuned": {"composite": 3.89, "relevance": 3.55,
                          "faithfulness": 4.45, "specificity": 3.65,
                          "cosine_score": 0.8386, "rouge": 0.5354,
                          "latency_s": 1.781},
        },
    },
    {
        "kind": "reported",
        "run_id": "smollm2_360m_smoke",
        "contributor": "Team (via Hari)",
        "model": "HuggingFaceTB/SmolLM2-360M-Instruct",
        "split": "test",
        "n_predictions": 20,
        "source": "origin/btt_setup_hn:SLM_Smoke_Test_Comparison.md#4",
        "notes": "Supplementary smoke test. Formatting and instruction "
                 "following were reported as unreliable.",
        "metrics": {
            "baseline": {"composite": 3.00, "cosine_score": 0.5246},
            "finetuned": {"composite": 3.55, "cosine_score": 0.6004},
        },
    },
    {
        "kind": "reported",
        "run_id": "qwen25_3b_smoke_ep3",
        "contributor": "Team (via Hari)",
        "model": "Qwen/Qwen2.5-3B-Instruct",
        "split": "test",
        "n_predictions": 20,
        "source": "origin/btt_setup_hn:SLM_Smoke_Test_Comparison.md#4",
        "notes": "Smoke-test report of the same model DK later ran with "
                 "per-prediction output (run qwen25_3b_pilot). Judge figures "
                 "differ between the two; kept separate rather than merged.",
        "metrics": {
            "baseline": {"composite": 2.85, "cosine_score": 0.7252},
            "finetuned": {"composite": 3.80, "cosine_score": 0.8077},
        },
    },
    {
        "kind": "reported",
        "run_id": "phi35_optimization_B",
        "contributor": "HN",
        "model": "microsoft/Phi-3.5-mini-instruct",
        "split": "val",
        "n_predictions": 15,
        "source": "origin/btt_setup_hn:experiments/phi_optimization/"
                  "Phi_Optimization_Results.md",
        "notes": "lr 1e-4 vs experiment A's 2e-4. Validation split only.",
        "metrics": {
            "baseline": {"composite": 4.0222, "relevance": 3.6667,
                         "faithfulness": 4.60, "specificity": 3.80,
                         "cosine_score": 0.7727, "rouge": 0.5029,
                         "bertscore": 0.9163, "latency_s": 1.5878},
            "finetuned": {"composite": 4.1111, "relevance": 3.80,
                          "faithfulness": 4.60, "specificity": 3.9333,
                          "cosine_score": 0.7694, "rouge": 0.5215,
                          "bertscore": 0.9169, "latency_s": 2.0690},
            "teacher": {"latency_s": 0.6342},
        },
    },
    {
        "kind": "reported",
        "run_id": "phi35_1000_tickets",
        "contributor": "HN",
        "model": "microsoft/Phi-3.5-mini-instruct",
        "split": "val",
        "n_predictions": 25,
        "source": "origin/btt_setup_hn:experiments/phi_optimization/"
                  "Phi_Optimization_Results.md#larger-dataset-experiment",
        "notes": "1000 tickets. Reclustered, so its validation set differs "
                 "from experiment A/B -- not directly comparable to them.",
        "metrics": {
            "baseline": {"composite": 3.6533, "relevance": 3.28,
                         "faithfulness": 4.24, "specificity": 3.44,
                         "cosine_score": 0.7248, "rouge": 0.4711,
                         "bertscore": 0.8979, "latency_s": 1.807},
            "finetuned": {"composite": 3.7333, "relevance": 3.40,
                          "faithfulness": 4.28, "specificity": 3.52,
                          "cosine_score": 0.7961, "rouge": 0.4752,
                          "bertscore": 0.9094, "latency_s": 2.061},
            "teacher": {"latency_s": 0.658},
        },
    },
    # ── From origin/btt_setup_mt:experiment-results.md ───────────────────
    # The primary record for the Gemma 3 4B and Qwen3-8B runs. Hari's
    # compilation summarises these, but this file carries the full tables,
    # including a 1000-ticket Gemma run the compilation does not mention.
    {
        "kind": "reported",
        "run_id": "gemma3_4b_1000_tickets",
        "contributor": "MT",
        "model": "google/gemma-3-4b-it",
        "split": "test",
        "n_predictions": 35,
        "source": "origin/btt_setup_mt:experiment-results.md"
                  "#gemma-3-4b-larger-dataset-run",
        "notes": "1000 tickets, ~38 clusters, 7 test clusters. Reclustered, "
                 "so not comparable with the 497-ticket run. Baseline "
                 "already scored 4.15, so the fine-tuning gain is +0.03. "
                 "Judge rejected its temperature setting; scoring was not "
                 "deterministic.",
        "metrics": {
            "baseline": {"composite": 4.15, "relevance": 3.89,
                         "faithfulness": 4.69, "specificity": 3.89,
                         "cosine_score": 0.8201, "rouge": 0.5322},
            "finetuned": {"composite": 4.18, "relevance": 3.97,
                          "faithfulness": 4.69, "specificity": 3.89,
                          "cosine_score": 0.8237, "rouge": 0.5758,
                          "latency_s": 1.562},
            "teacher": {"latency_s": 0.65},
        },
    },
    {
        "kind": "reported",
        "run_id": "qwen3_8b_smoke_ep3",
        "contributor": "MT",
        "model": "Qwen/Qwen3-8B",
        "split": "test",
        "n_predictions": 20,
        "source": "origin/btt_setup_mt:experiment-results.md"
                  "#qwen3-8b-unblocked",
        "notes": "Ran after a pipeline memory fix. Cosine fell while the "
                 "judge composite rose by 1.03 -- the metrics disagree.",
        "metrics": {
            "baseline": {"composite": 2.92, "relevance": 2.90,
                         "faithfulness": 3.15, "specificity": 2.70,
                         "cosine_score": 0.4333, "rouge": 0.1136},
            "finetuned": {"composite": 3.95, "relevance": 3.95,
                          "faithfulness": 4.30, "specificity": 3.60,
                          "cosine_score": 0.3406, "rouge": 0.1073,
                          "latency_s": 5.434},
            "teacher": {"latency_s": 0.80},
        },
    },
    {
        "kind": "reported",
        "run_id": "gemma3_4b_ep6_lr3e4",
        "contributor": "MT",
        "model": "google/gemma-3-4b-it",
        "split": "test",
        "n_predictions": 20,
        "source": "origin/btt_setup_mt:experiment-results.md"
                  "#gemma-3-4b-hyperparameter-experiment",
        "notes": "6 epochs + lr 3e-4 changed together; regressed vs the "
                 "3-epoch run.",
        "metrics": {
            "baseline": {"composite": 3.62, "relevance": 3.35,
                         "faithfulness": 4.10, "specificity": 3.40},
            "finetuned": {"composite": 3.73, "relevance": 3.45,
                          "faithfulness": 4.25, "specificity": 3.50,
                          "cosine_score": 0.7571},
        },
    },
    # ── From origin/btt_ks ───────────────────────────────────────────────
    {
        "kind": "final_metrics",
        "branch": "origin/btt_ks",
        "path": "experiments/llama3.2_3b/final_metrics.json",
        "run_id": "llama32_3b_smoke_ep3",
        "contributor": "KS",
        "model": "meta-llama/Llama-3.2-3B-Instruct",
        "split": "test",
        "n_predictions": 20,
        "notes": "500 samples, 3 epochs. The run Helen's zips also cover; "
                 "kept separate because the judge figures differ.",
    },
]


def import_reported(src: dict) -> list[dict]:
    """
    Build summary rows from figures transcribed out of a markdown report.

    Only the metrics the report actually states are written; everything else
    stays blank. `source_path` names the report and section so any value can
    be traced back.
    """
    rows = []
    for role, metrics in src["metrics"].items():
        row = blank_row()
        model = src["model"] if role != "teacher" else "claude-haiku-4-5"
        row.update({
            "model_name": model,
            "model_owner": resolve_owner(model),
            "prompt_id": "ALL",
            "batch": "NO",
            "batch_size": "1",
            "run_id": src["run_id"],
            "cluster_id": "ALL",
            "split": src.get("split", "test"),
            "model_role": role,
            "contributor": src["contributor"],
            "n_predictions": str(src.get("n_predictions", "")),
            "source_path": src["source"],
            "notes": src.get("notes", ""),
        })
        for key, val in metrics.items():
            row[key] = str(val)
        if metrics.get("relevance"):
            # These reports label the dimension "equivalence"; it is stored in
            # the relevance column like every other reference-mode run.
            row["relevance_source"] = "equivalence"
        rows.append(row)
    return rows


def git_show(branch: str, path: str) -> str | None:
    """Read a file out of a branch without checking it out."""
    try:
        return subprocess.run(
            ["git", "show", f"{branch}:{path}"],
            capture_output=True, text=True, check=True,
        ).stdout
    except subprocess.CalledProcessError:
        return None


def blank_row() -> dict:
    row = {k: "" for k in FULL_HEADER}
    row["row_kind"] = "summary"
    return row


def read_csv_text(text: str | None) -> list[dict]:
    if not text:
        return []
    return list(csv.DictReader(io.StringIO(text)))


def f(value) -> str:
    """Keep a numeric cell as-is, blanking anything unparseable."""
    if value in (None, ""):
        return ""
    try:
        float(value)
        return str(value)
    except (TypeError, ValueError):
        return ""


def import_pipeline_summary(src: dict) -> list[dict]:
    """
    Build summary rows from a standard pipeline run's summary CSVs.

    judge_summary.csv and metrics_summary.csv are both keyed by
    (split, model); business_eval.csv holds one latency figure per role for
    the whole run, so it is applied to every split of that role.
    """
    base = f"{src['dir']}"
    judge = read_csv_text(git_show(src["branch"], f"{base}/judge_summary.csv"))
    metrics = read_csv_text(git_show(src["branch"], f"{base}/metrics_summary.csv"))
    business = read_csv_text(git_show(src["branch"], f"{base}/business_eval.csv"))

    if not judge and not metrics:
        print(f"  [skip] {src['run_id']}: no summary CSVs found", file=sys.stderr)
        return []

    biz = {r["metric"]: r["value"] for r in business} if business else {}
    metric_idx = {(r["split"], r["model"]): r for r in metrics}

    rows = []
    for jr in judge:
        split, role = jr.get("split", ""), jr.get("model", "")
        # A row with no composite recorded carries no information.
        if not jr.get("composite"):
            continue

        mr = metric_idx.get((split, role), {})
        model = src["teacher"] if role == "teacher" else src["model"]

        lat = biz.get(f"slm_inference_latency_mean_s_{role}", "")
        if role == "teacher":
            lat = biz.get("label_gen_latency_mean_s", "")

        row = blank_row()
        row.update({
            "model_name": model,
            "model_owner": resolve_owner(model),
            "prompt_id": "ALL",          # the mean spans every prompt
            "latency_s": f(lat),
            "batch": "NO",
            "batch_size": "1",
            "faithfulness": f(jr.get("faithfulness")),
            # This pipeline's judge rates equivalence, not relevance.
            "relevance": f(jr.get("equivalence")),
            "specificity": f(jr.get("specificity")),
            "composite": f(jr.get("composite")),
            "cosine_score": f(mr.get("cosine_sim_same")),
            "rouge": f(mr.get("rouge_l_same")),
            "bertscore": f(mr.get("bertscore_f1_same")),
            "run_id": src["run_id"],
            "cluster_id": "ALL",
            "split": split,
            "model_role": role,
            "relevance_source": "equivalence" if jr.get("equivalence") else "",
            "contributor": src["contributor"],
            "n_predictions": "",         # not recorded in these summaries
            "source_path": f"{src['branch']}:{base}",
            "notes": src.get("notes", ""),
        })
        rows.append(row)
    return rows


def import_final_metrics(src: dict) -> list[dict]:
    """
    Build summary rows from a hand-rolled final_metrics.json.

    These files record a baseline and a fine-tuned figure per metric rather
    than a table, so each metric is read from its own key.
    """
    text = git_show(src["branch"], src["path"])
    if not text:
        print(f"  [skip] {src['run_id']}: {src['path']} not found", file=sys.stderr)
        return []
    data = json.loads(text)

    rows = []
    for role, judge_key, cos_key in (
        ("baseline", "baseline_judge_score", "baseline_cosine_similarity"),
        ("finetuned", "finetuned_judge_score", "finetuned_cosine_similarity"),
    ):
        if judge_key not in data and cos_key not in data:
            continue
        row = blank_row()
        row.update({
            "model_name": src["model"],
            "model_owner": resolve_owner(src["model"]),
            "prompt_id": "ALL",
            "batch": "NO",
            "batch_size": "1",
            # Only an overall judge score is recorded; the three dimensions
            # behind it were not kept, so they stay blank rather than being
            # back-filled from the composite.
            "composite": f(data.get(judge_key)),
            "cosine_score": f(data.get(cos_key)),
            "run_id": src["run_id"],
            "cluster_id": "ALL",
            "split": src.get("split", "test"),
            "model_role": role,
            "contributor": src["contributor"],
            "n_predictions": str(src.get("n_predictions", "")),
            "source_path": f"{src['branch']}:{src['path']}",
            "notes": src.get("notes", ""),
        })
        rows.append(row)
    return rows


def collect() -> list[dict]:
    rows = []
    for src in SOURCES:
        if src["kind"] == "pipeline_summary":
            got = import_pipeline_summary(src)
        elif src["kind"] == "final_metrics":
            got = import_final_metrics(src)
        elif src["kind"] == "reported":
            got = import_reported(src)
        else:
            print(f"  [skip] unknown kind {src['kind']}", file=sys.stderr)
            continue
        print(f"  {src['run_id']}: {len(got)} summary row(s)", file=sys.stderr)
        rows.extend(got)
    return rows


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Import summary-level results into the consolidated CSV."
    )
    p.add_argument("--merge-into", type=Path, default=None)
    p.add_argument("-o", "--output", type=Path, default=None)
    p.add_argument("--list", action="store_true",
                   help="print what would be imported and exit")
    args = p.parse_args(argv)

    rows = collect()
    if not rows:
        print("nothing imported", file=sys.stderr)
        return 1

    if args.list:
        for r in rows:
            print(f"{r['run_id']:24s} {r['split']:6s} {r['model_role']:10s} "
                  f"composite={r['composite'] or '--':8s} {r['model_name']}")
        return 0

    if not args.merge_into and not args.output:
        p.error("provide --merge-into or --output (or --list)")

    target = args.merge_into or args.output
    out_rows = merge_into_shared(rows, args.merge_into) if args.merge_into else rows

    # Existing per-prediction rows predate the extra columns; label them so
    # the two kinds stay distinguishable after the merge.
    for r in out_rows:
        for col in FULL_HEADER:
            r.setdefault(col, "")
        if not r.get("row_kind"):
            r["row_kind"] = "prediction"

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FULL_HEADER, extrasaction="ignore")
        w.writeheader()
        w.writerows(out_rows)
    tmp.replace(target)

    kinds: dict[str, int] = {}
    for r in out_rows:
        kinds[r["row_kind"]] = kinds.get(r["row_kind"], 0) + 1
    print(f"wrote {target} ({len(out_rows)} rows: "
          + ", ".join(f"{v} {k}" for k, v in sorted(kinds.items())) + ")",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
