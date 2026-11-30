"""
analysis/cross_model.py

Cross-model analysis over the consolidated prediction CSV.

Answers the four questions the advisor posed, across every model family a
teammate has contributed:

  Q1  Which fine-tuned SLM has the best composite / lowest cost / fastest
      inference?
  Q2  Which SLM improved most from fine-tuning (baseline vs fine-tuned)?
  Q3  How does model size affect performance?
  Q4  How does batch size affect composite / cost / latency?

Plus the analysis that reconciles the contradictory latency results across
model families (see LATENCY NORMALISATION below).

Reads the long-format CSV produced by `consolidate.py`, so it works on one
person's run or the merged team file without changes.

Usage
-----
    python analysis/cross_model.py                       # default CSV path
    python analysis/cross_model.py --csv path/to/team_predictions.csv
    python analysis/cross_model.py --split test --markdown findings.md

LATENCY NORMALISATION
---------------------
Teams have reported fine-tuning making inference both faster (Llama-3.2-3B)
and slower (Qwen2.5-1.5B, Phi-3.5). Raw seconds-per-label confounds model
speed with output length: a model that emits longer labels takes longer per
label while being no slower per token. This script therefore reports
seconds-per-word alongside seconds-per-label, which is the comparison that is
actually controlled across model families.
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

DEFAULT_CSV = Path("results/consolidated_predictions.csv")

# Parameter counts in billions, for the size-vs-performance question. Keyed by
# a lowercase substring of the model name so new teammates' models match
# without edits. Order matters: longest/most specific keys first.
SIZE_HINTS = [
    ("llama-3.2-3b", 3.0),
    ("llama-3.1-8b", 8.0),
    ("qwen2.5-1.5b", 1.5),
    ("qwen2.5-3b", 3.0),
    ("qwen2.5-7b", 7.0),
    ("qwen3-8b", 8.0),
    ("gemma-3-4b", 4.0),
    ("gemma-2-9b", 9.0),
    ("phi-3.5-mini", 3.8),
    ("smollm2-360m", 0.36),
    ("smollm2-1.7b", 1.7),
    ("mistral-7b", 7.0),
]


def model_size_b(model_name: str) -> float | None:
    """Parameter count in billions, or None if the model isn't recognised."""
    low = model_name.lower()
    for key, size in SIZE_HINTS:
        if key in low:
            return size
    return None


def fnum(value) -> float | None:
    """Parse a metric cell, treating blanks as missing rather than zero."""
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def mean(values: list[float]) -> float | None:
    vals = [v for v in values if v is not None]
    return st.mean(vals) if vals else None


def fmt(value, places: int = 4, dash: str = "--") -> str:
    """Format a number for a table cell, or a dash when it is missing."""
    if value is None:
        return dash
    if isinstance(value, float) and math.isnan(value):
        return dash
    return f"{value:.{places}f}"


def words(text: str) -> int:
    return len(text.split()) if text else 0


def pearson(xs: list[float], ys: list[float]) -> float | None:
    """
    Pearson correlation, implemented directly.

    `statistics.correlation` is 3.10+, but Colab and local environments differ
    (3.9 here, 3.10/3.11 on Colab), so this keeps the script portable.
    """
    n = len(xs)
    if n < 2 or n != len(ys):
        return None
    mx, my = st.mean(xs), st.mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0 or dy == 0:
        return None  # no variation in one axis
    return num / (dx * dy)


# ── Bootstrap ─────────────────────────────────────────────────────────────────
# Clusters are the independent unit: the five prompts within a cluster score
# the same underlying tickets and are not independent of one another. A
# naive per-prediction bootstrap would therefore overstate precision. We
# resample CLUSTERS with replacement, which is the same cluster-bootstrap the
# rest of the project uses.
#
# Below this many clusters the CI is not trustworthy: resampling draws from
# only a handful of distinct values, so the interval is driven by whether a
# single outlying cluster happens to be included. Runs under the floor are
# reported with their CI marked unreliable rather than called significant.
MIN_CLUSTERS_FOR_CI = 10

def cluster_bootstrap_ci(
    paired: dict[str, list[float]],
    n_resamples: int = 10_000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float] | None:
    """
    Percentile CI for a mean paired difference, resampling clusters.

    `paired` maps cluster_id -> list of per-prediction differences in that
    cluster. Returns None when there are too few clusters to resample.
    """
    import random

    keys = [k for k, v in paired.items() if v]
    if len(keys) < 2:
        return None

    rng = random.Random(seed)
    means = []
    for _ in range(n_resamples):
        picked = [keys[rng.randrange(len(keys))] for _ in keys]
        vals = [v for k in picked for v in paired[k]]
        if vals:
            means.append(st.mean(vals))
    if not means:
        return None
    means.sort()
    lo = means[int((alpha / 2) * len(means))]
    hi = means[min(len(means) - 1, int((1 - alpha / 2) * len(means)))]
    return lo, hi


def required_n(gain: float, sd: float, power: float = 0.80) -> int | None:
    """
    Paired-sample size needed to detect `gain` at the given power, alpha=.05.

    Uses the normal approximation n = ((z_a/2 + z_b) / dz)^2, which is close
    enough for planning and avoids a scipy dependency.
    """
    if not gain or not sd or sd == 0:
        return None
    dz = abs(gain) / sd
    if dz == 0:
        return None
    z_alpha, z_beta = 1.959964, 0.841621  # two-sided .05, power .80
    return math.ceil(((z_alpha + z_beta) / dz) ** 2)


# ── Grouping ──────────────────────────────────────────────────────────────────

def load(csv_path: Path, split: str | None) -> list[dict]:
    if not csv_path.exists():
        sys.exit(f"no such CSV: {csv_path}\nRun analysis/consolidate.py first.")
    with csv_path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if split:
        rows = [r for r in rows if r.get("split", "") == split]
    return rows


def is_summary(row: dict) -> bool:
    """
    True for a row that holds a MEAN rather than a single prediction.

    Summary rows come from runs that only ever published aggregate numbers.
    They are fine for reporting and ranking, but they carry no spread, so any
    paired test, bootstrap or power calculation over them would be
    meaningless -- one row cannot disagree with itself.
    """
    return row.get("row_kind") == "summary"


def group_key(row: dict) -> tuple[str, str, str, str]:
    """
    A model within a run, at a given batch size.

    `model_role` is part of the key because baseline and fine-tuned share the
    same `model_name` (the fine-tuned model is the same checkpoint plus a LoRA
    adapter). Leaving it out silently merges the two into one group and makes
    every fine-tuned comparison disappear.
    """
    return (
        row["run_id"],
        row["model_name"],
        row["model_role"],
        row.get("batch_size", "1"),
    )


def summarise_group(rows: list[dict]) -> dict:
    """Aggregate one model's predictions into the headline numbers."""
    lat = [fnum(r["latency_s"]) for r in rows]
    wc = [words(r["output_of_model"]) for r in rows]
    per_word = [
        l / w for l, w in zip(lat, wc) if l is not None and w > 0
    ]
    return {
        "n": len(rows),
        "n_scored": sum(1 for r in rows if fnum(r["composite"]) is not None),
        "composite": mean([fnum(r["composite"]) for r in rows]),
        "faithfulness": mean([fnum(r["faithfulness"]) for r in rows]),
        "relevance": mean([fnum(r["relevance"]) for r in rows]),
        "specificity": mean([fnum(r["specificity"]) for r in rows]),
        "cosine": mean([fnum(r["cosine_score"]) for r in rows]),
        "rouge": mean([fnum(r["rouge"]) for r in rows]),
        "bertscore": mean([fnum(r["bertscore"]) for r in rows]),
        "latency_s": mean(lat),
        "words": mean([float(w) for w in wc]),
        "s_per_word": mean(per_word),
        "cost": mean([fnum(r["estimated_cost_usd"]) for r in rows]),
        "role": rows[0]["model_role"],
        "model": rows[0]["model_name"],
        "run_id": rows[0]["run_id"],
        "batch_size": rows[0].get("batch_size", "1"),
        "contributor": rows[0].get("contributor", ""),
    }


def paired_diffs(
    rows: list[dict], metric: str, run_id: str
) -> tuple[list[float], dict[str, list[float]]]:
    """
    Per-item fine-tuned minus baseline differences within one run.

    Items are matched on (cluster_id, prompt_id, batch_size) so the comparison
    is genuinely paired. Returns the flat list plus a cluster-keyed dict for
    the cluster bootstrap.
    """
    base, fine = {}, {}
    for r in rows:
        if r["run_id"] != run_id:
            continue
        # A summary row is a mean over many predictions; pairing it with
        # another mean would yield a single "difference" with no spread,
        # which the bootstrap would then treat as real data.
        if is_summary(r):
            continue
        key = (r["cluster_id"], r["prompt_id"], r.get("batch_size", "1"))
        val = fnum(r[metric])
        if val is None:
            continue
        if r["model_role"] == "baseline":
            base[key] = val
        elif r["model_role"] == "finetuned":
            fine[key] = val

    flat, by_cluster = [], defaultdict(list)
    for key in base.keys() & fine.keys():
        diff = fine[key] - base[key]
        flat.append(diff)
        by_cluster[key[0]].append(diff)
    return flat, dict(by_cluster)


# ── Report sections ───────────────────────────────────────────────────────────

def section_leaderboard(groups: list[dict]) -> list[str]:
    """Q1: best composite / cheapest / fastest among fine-tuned models."""
    out = ["## Q1. Best fine-tuned model", ""]
    fine = [g for g in groups if g["role"] == "finetuned"]
    if not fine:
        return out + ["No fine-tuned rows found.", ""]

    out += [
        "| Model | Run | Batch | n | Composite | s/label | s/word | $/label |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for g in sorted(fine, key=lambda x: (-(x["composite"] or -1), x["model"])):
        out.append(
            f"| {g['model']} | {g['run_id'][:22]} | {g['batch_size']} | {g['n']} "
            f"| {fmt(g['composite'], 3)} | {fmt(g['latency_s'])} "
            f"| {fmt(g['s_per_word'])} | {fmt(g['cost'], 6)} |"
        )
    out.append("")

    def best(pool, key, reverse=False, label=""):
        vals = [g for g in pool if g[key] is not None]
        if not vals:
            return None
        pick = (max if reverse else min)(vals, key=lambda x: x[key])
        return (f"- **{label}:** {pick['model']} "
                f"(batch {pick['batch_size']}) at {fmt(pick[key], 4)}")

    # Batch 1 is the only like-for-like model comparison: batching changes
    # throughput by up to 5x, so a batched run would otherwise win on speed
    # and cost purely because of how it was served.
    b1 = [g for g in fine if g["batch_size"] == "1"]
    if b1:
        out += ["**Like-for-like (batch 1):**", ""]
        for line in filter(None, [
            best(b1, "composite", reverse=True, label="Best composite"),
            best(b1, "latency_s", label="Fastest per label"),
            best(b1, "s_per_word", label="Fastest per word"),
            best(b1, "cost", label="Cheapest per label"),
        ]):
            out.append(line)
        out.append("")

    batched = [g for g in fine if g["batch_size"] != "1"]
    if batched:
        out += [
            "**Best achievable including batching** (a deployment result, not "
            "a model comparison):",
            "",
        ]
        for line in filter(None, [
            best(fine, "latency_s", label="Fastest per label"),
            best(fine, "cost", label="Cheapest per label"),
        ]):
            out.append(line)
        out.append("")
    return out


def section_improvement(rows: list[dict], groups: list[dict]) -> list[str]:
    """Q2: which model improved most, with cluster-bootstrap CIs."""
    out = [
        "## Q2. Improvement from fine-tuning",
        "",
        "Paired per-item differences (fine-tuned minus baseline), matched on",
        "(cluster, prompt, batch size). CIs resample **clusters**, since prompts",
        "within a cluster are not independent.",
        "",
        "| Model | Run | n pairs | Clusters | Composite gain | 95% CI | Significant | n for 80% power |",
        "|---|---|---:|---:|---:|---:|---|---:|",
    ]
    underpowered = []

    runs = sorted({g["run_id"] for g in groups})
    any_row = False
    for run_id in runs:
        diffs, by_cluster = paired_diffs(rows, "composite", run_id)
        if not diffs:
            continue
        any_row = True
        gain = st.mean(diffs)
        sd = st.stdev(diffs) if len(diffs) > 1 else 0.0
        ci = cluster_bootstrap_ci(by_cluster)
        model = next(
            (g["model"] for g in groups
             if g["run_id"] == run_id and g["role"] == "finetuned"),
            next((g["model"] for g in groups if g["run_id"] == run_id), "?"),
        )
        n_clusters = len(by_cluster)
        if ci is None:
            ci_txt, sig = "--", "--"
        elif n_clusters < MIN_CLUSTERS_FOR_CI:
            # Too few clusters for the interval to mean anything. Show it,
            # but refuse to call it significant either way.
            ci_txt = f"[{ci[0]:+.3f}, {ci[1]:+.3f}]"
            sig = "unreliable"
            underpowered.append((run_id, n_clusters))
        else:
            ci_txt = f"[{ci[0]:+.3f}, {ci[1]:+.3f}]"
            sig = "**yes**" if (ci[0] > 0 or ci[1] < 0) else "no"
        need = required_n(gain, sd)
        out.append(
            f"| {model} | {run_id[:22]} | {len(diffs)} | {n_clusters} "
            f"| {gain:+.3f} | {ci_txt} | {sig} | {need or '--'} |"
        )

    if not any_row:
        return out[:3] + ["No paired baseline/fine-tuned rows found.", ""]

    out += [
        "",
        "A CI containing zero means the data cannot distinguish the gain from",
        "noise. Read it together with the power column: a small gain may need",
        "an infeasible sample size, which is a finding about effect size, not a",
        "failure of the experiment.",
        "",
    ]

    if underpowered:
        runs_txt = ", ".join(
            f"`{r[:22]}` ({n} clusters)" for r, n in underpowered
        )
        out += [
            f"> **CI marked unreliable** for {runs_txt}. The cluster bootstrap",
            f"> resamples from fewer than {MIN_CLUSTERS_FOR_CI} distinct cluster",
            "> means, so the interval is determined largely by whether one",
            "> outlying cluster is drawn. A narrow interval here is an artifact",
            "> of having few clusters, **not** evidence of a reliable effect --",
            "> a smaller gain can appear 'significant' while a larger one does",
            "> not. Do not present these as significance tests; report the gain",
            "> and the required sample size instead.",
            "",
        ]
    return out


def section_size(groups: list[dict]) -> list[str]:
    """Q3: parameter count vs quality and speed."""
    out = [
        "## Q3. Model size vs performance",
        "",
        "Batch 1 only. A model evaluated at several batch sizes would otherwise",
        "contribute one point per batch size, weighting the correlation toward",
        "whoever ran the widest batch sweep.",
        "",
    ]
    # One point per (model, run) at batch 1, so a batch sweep does not
    # multiply a single model's influence on the correlation.
    fine = [
        g for g in groups
        if g["role"] == "finetuned"
        and g["batch_size"] == "1"
        and model_size_b(g["model"]) is not None
    ]
    if len(fine) < 2:
        return out + [
            "Needs fine-tuned rows from at least two model sizes. "
            f"Currently have {len(fine)}. Add teammates' runs to the CSV.",
            "",
        ]

    out += [
        "| Model | Params (B) | Composite | s/label | s/word |",
        "|---|---:|---:|---:|---:|",
    ]
    for g in sorted(fine, key=lambda x: model_size_b(x["model"]) or 0):
        out.append(
            f"| {g['model']} | {model_size_b(g['model'])} "
            f"| {fmt(g['composite'], 3)} | {fmt(g['latency_s'])} "
            f"| {fmt(g['s_per_word'])} |"
        )
    out.append("")

    pairs = [
        (model_size_b(g["model"]), g["composite"])
        for g in fine if g["composite"] is not None
    ]
    if len(pairs) >= 3:
        r = pearson([p[0] for p in pairs], [p[1] for p in pairs])
        if r is not None:
            out.append(
                f"Pearson r (size vs composite) = **{r:+.3f}** over "
                f"{len(pairs)} models. With this few points it is descriptive "
                "only -- do not present it as evidence of a scaling law."
            )
        out.append("")
    return out


def section_batch(groups: list[dict]) -> list[str]:
    """Q4: batch size vs quality, latency and cost."""
    out = ["## Q4. Batch size effects", ""]
    by_batch = defaultdict(list)
    for g in groups:
        if g["role"] == "finetuned":
            by_batch[g["batch_size"]].append(g)

    if len(by_batch) < 2:
        have = ", ".join(sorted(by_batch)) or "none"
        return out + [
            f"Only batch size(s) {have} present. This pipeline runs unbatched;",
            "batch comparisons need a teammate's batched run in the CSV.",
            "",
        ]

    out += [
        "| Batch | n | Composite | s/label | Speedup vs batch 1 | $/label |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    base_lat = None
    for bs in sorted(by_batch, key=lambda b: int(b) if b.isdigit() else 0):
        gs = by_batch[bs]
        lat = mean([g["latency_s"] for g in gs])
        comp = mean([g["composite"] for g in gs])
        cost = mean([g["cost"] for g in gs])
        if bs == "1":
            base_lat = lat
        speedup = (
            f"{base_lat / lat:.2f}x" if base_lat and lat else "--"
        )
        out.append(
            f"| {bs} | {sum(g['n'] for g in gs)} | {fmt(comp, 3)} "
            f"| {fmt(lat)} | {speedup} | {fmt(cost, 6)} |"
        )
    return out + [""]


def section_latency_reconciliation(rows: list[dict], groups: list[dict]) -> list[str]:
    """
    The cross-family latency contradiction, and the per-token view that
    resolves it.
    """
    out = [
        "## Latency: reconciling the cross-family contradiction",
        "",
        "Teams have reported fine-tuning making inference both faster and",
        "slower. Seconds-per-label confounds speed with output length. Holding",
        "length constant by dividing through words tests whether the model is",
        "genuinely slower per unit of output.",
        "",
        "Batch 1 only, so batching speedups do not confound the comparison.",
        "",
        "| Run | Role | Words/label | s/label | s/word |",
        "|---|---|---:|---:|---:|",
    ]
    b1 = [g for g in groups if g["batch_size"] == "1"]
    no_text = sorted({
        g["run_id"] for g in b1 if not g["words"]
    })
    for g in sorted(b1, key=lambda x: (x["run_id"], x["role"])):
        # A run whose export omitted the label text has no word count. Show a
        # dash, not 0.00, which would read as a measured value.
        wtxt = fmt(g["words"], 2) if g["words"] else "--"
        out.append(
            f"| {g['run_id'][:22]} | {g['role']} | {wtxt} "
            f"| {fmt(g['latency_s'])} | {fmt(g['s_per_word'])} |"
        )
    out.append("")

    if no_text:
        out += [
            "> **Per-word latency unavailable** for "
            + ", ".join(f"`{r[:24]}`" for r in no_text)
            + ". Those exports omit the generated label text, so output length",
            "> cannot be recovered. Ask the contributor to re-export with the",
            "> `output_of_model` column, or supply their mean tokens/label --",
            "> without it their run cannot join the cross-family latency",
            "> comparison.",
            "",
        ]

    # Compare baseline vs fine-tuned on both views, per run.
    for run_id in sorted({g["run_id"] for g in b1}):
        b = next((g for g in b1
                  if g["run_id"] == run_id and g["role"] == "baseline"), None)
        f = next((g for g in b1
                  if g["run_id"] == run_id and g["role"] == "finetuned"), None)
        if not b or not f or not b["latency_s"] or not f["latency_s"]:
            continue
        if not b["s_per_word"] or not f["s_per_word"]:
            continue
        lab = b["latency_s"] / f["latency_s"]
        wrd = b["s_per_word"] / f["s_per_word"]
        delta = (f["words"] or 0) - (b["words"] or 0)
        out += [
            f"- **{run_id}** ({f['model']}): fine-tuned is **{lab:.2f}x** the "
            f"baseline's speed per label, but **{wrd:.2f}x** per word. Its "
            f"labels are **{delta:+.2f} words** long.",
        ]
    out += [
        "",
        "If the per-word ratio sits near 1.00 while the per-label ratio does",
        "not, the latency difference is an output-length effect, not a speed",
        "effect -- and the direction flips with whichever way fine-tuning moved",
        "label length. Report per-word for cross-family claims.",
        "",
    ]
    return out


def section_coverage(rows: list[dict], groups: list[dict]) -> list[str]:
    """What is actually in the CSV, so gaps are visible before slide-building."""
    contributors = sorted({r.get("contributor", "") for r in rows if r.get("contributor")})
    models = sorted({g["model"] for g in groups})
    runs = sorted({g["run_id"] for g in groups})
    scored = sum(1 for r in rows if fnum(r["composite"]) is not None)
    n_sum = sum(1 for r in rows if is_summary(r))
    n_pred = len(rows) - n_sum
    out = [
        "## Coverage",
        "",
        f"- Rows: **{len(rows)}** ({scored} with judge scores, "
        f"{100 * scored / len(rows):.0f}%)",
        f"- Per-prediction rows: **{n_pred}** (usable for statistics)",
        f"- Summary rows: **{n_sum}** (means only -- excluded from all tests)",
        f"- Runs: **{len(runs)}**",
        f"- Models: {', '.join(models)}",
        f"- Contributors: {', '.join(contributors) or '(none recorded)'}",
        f"- Batch sizes: {', '.join(sorted({g['batch_size'] for g in groups}))}",
        "",
    ]
    return out


def section_summary_runs(rows: list[dict]) -> list[str]:
    """
    Runs that published only aggregate means.

    Listed separately so their numbers are visible without implying they
    can be tested. A mean has no spread, so these rows support ranking and
    reporting but no CI, no paired test and no power calculation.
    """
    srows = [r for r in rows if is_summary(r)]
    if not srows:
        return []

    out = [
        "## Summary-only runs (means, not per-prediction data)",
        "",
        "These runs published aggregate numbers only. They are shown for",
        "completeness and are **excluded from every test above**: a mean",
        "carries no spread, so it cannot produce a CI or a p-value. To bring",
        "one of these into the statistics, its owner needs to commit the",
        "per-cluster files (`llm_by_cluster.csv`, `nonllm_by_cluster.csv`,",
        "`latency_by_cluster.csv`, `labels_by_cluster.csv`).",
        "",
        "| Run | Contributor | Split | Role | Model | Composite | Cosine | s/label |",
        "|---|---|---|---|---|---:|---:|---:|",
    ]
    for r in sorted(srows, key=lambda x: (x["run_id"], x["split"], x["model_role"])):
        out.append(
            f"| {r['run_id']} | {r.get('contributor', '')} | {r['split']} "
            f"| {r['model_role']} | {r['model_name']} "
            f"| {fmt(fnum(r['composite']), 3)} "
            f"| {fmt(fnum(r['cosine_score']))} "
            f"| {fmt(fnum(r['latency_s']))} |"
        )
    out.append("")

    # Surface the baseline-vs-finetuned direction, which is the whole point
    # of including these runs even though they cannot be tested.
    by_run: dict[str, dict[str, float]] = defaultdict(dict)
    for r in srows:
        val = fnum(r["composite"])
        if val is not None and r["model_role"] in ("baseline", "finetuned"):
            by_run[(r["run_id"], r["split"])][r["model_role"]] = val
    deltas = []
    for (run, split), d in sorted(by_run.items()):
        if "baseline" in d and "finetuned" in d:
            deltas.append((run, split, d["finetuned"] - d["baseline"]))
    if deltas:
        out += ["**Direction of the fine-tuning change** (untested):", ""]
        for run, split, delta in deltas:
            arrow = "improved" if delta > 0 else "regressed" if delta < 0 else "unchanged"
            out.append(f"- `{run}` ({split}): **{delta:+.3f}** -- {arrow}")
        out.append("")
    return out


def build_report(rows: list[dict], split: str | None) -> str:
    # Groups drive the leaderboard, size and batch sections, which compare
    # models against one another. Summary rows are means over a whole run and
    # would sit in those tables as if they were a model's measured average, so
    # they are kept out and reported in their own section instead.
    buckets: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        if is_summary(r):
            continue
        buckets[group_key(r)].append(r)
    groups = [summarise_group(v) for v in buckets.values()]

    head = [
        "# Cross-model analysis",
        "",
        f"Split: `{split or 'all'}`. Generated by `analysis/cross_model.py` "
        "from the consolidated prediction CSV.",
        "",
    ]
    return "\n".join(
        head
        + section_coverage(rows, groups)
        + section_leaderboard(groups)
        + section_improvement(rows, groups)
        + section_size(groups)
        + section_batch(groups)
        + section_latency_reconciliation(rows, groups)
        + section_summary_runs(rows)
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Cross-model analysis over the consolidated prediction CSV."
    )
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument(
        "--split", default="test",
        help="split to analyse; pass '' for all splits (default: test)",
    )
    parser.add_argument(
        "--markdown", type=Path, default=None,
        help="also write the report to this file",
    )
    args = parser.parse_args(argv)

    split = args.split or None
    rows = load(args.csv, split)
    if not rows:
        sys.exit(f"no rows in {args.csv} for split '{split}'")

    report = build_report(rows, split)
    print(report)

    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(report + "\n", encoding="utf-8")
        print(f"\n[wrote {args.markdown}]", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
