"""
analysis/consolidate.py

Flatten a phase-1 `evaluation/` output folder into the team's canonical
17-column long-format CSV (one row per model x prompt x cluster).

The pipeline writes evaluation results in WIDE format: one row per
(cluster_id, prompt_id) with `_teacher` / `_baseline` / `_finetuned` column
suffixes, spread across five files. The team schema wants LONG format: one row
per prediction. This script does that reshape and nothing else -- it computes no
new metrics and calls no APIs, so it is cheap, deterministic and runs anywhere.

Usage
-----
    python analysis/consolidate.py --eval-dir path/to/evaluation
    python analysis/consolidate.py --zip evaluation-20261027T235631Z-1-001.zip

    # several runs into one CSV
    python analysis/consolidate.py --zip run_a.zip --zip run_b.zip -o merged.csv

    # Colab: auto-discover every run on Drive and append to the team CSV.
    # Safe to re-run -- re-processing a run replaces its rows, never
    # duplicates them, and never touches other contributors' rows.
    python analysis/consolidate.py --drive --contributor "Your Name" \
        --merge-into /content/drive/MyDrive/slm-distillation/team_predictions.csv

Known gaps (see KNOWN_GAPS below and the generated _README):
  * `input_to_model` is empty -- ticket text is not kept in the eval exports.
  * `relevance` is filled from the judge's *equivalence* score.
  * quality metrics only exist for clusters the judge sampled.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

try:
    import yaml
except ImportError:
    yaml = None

logger = logging.getLogger("consolidate")

# ── Canonical team schema ─────────────────────────────────────────────────────
# Order matters: teammates' CSVs are concatenated on this header.
SCHEMA = [
    "model_name",
    "model_owner",
    "prompt_id",
    "actual_prompt",
    "input_to_model",
    "output_of_model",
    "latency_s",
    "batch",
    "batch_size",
    "faithfulness",
    "relevance",
    "specificity",
    "composite",
    "cosine_score",
    "rouge",
    "bertscore",
    "estimated_cost_usd",
]

# Provenance columns appended after the 17. They let us merge runs, filter by
# split, and audit substitutions without breaking the agreed schema.
PROVENANCE = [
    "run_id",
    "cluster_id",
    "split",
    "model_role",
    "relevance_source",
    "contributor",
]

HEADER = SCHEMA + PROVENANCE

# ── Model ownership ───────────────────────────────────────────────────────────
# Maps a HF model id (or API model name) to the owning org for the
# "Model Owner" column. Prefix match, longest first.
OWNERS = {
    "meta-llama/": "Meta",
    "google/": "Google",
    "Qwen/": "Alibaba",
    "microsoft/": "Microsoft",
    "mistralai/": "Mistral AI",
    "HuggingFaceTB/": "Hugging Face",
    "unsloth/": "Unsloth",
    "claude": "Anthropic",
    "gpt-": "OpenAI",
}


def resolve_owner(model_name: str) -> str:
    """Best-effort owner lookup; falls back to the HF org prefix."""
    low = model_name.lower()
    for prefix, owner in OWNERS.items():
        if low.startswith(prefix.lower()):
            return owner
    if "/" in model_name:
        return model_name.split("/", 1)[0]
    return "UNKNOWN"


# ── Teacher API pricing ───────────────────────────────────────────────────────
# Only used to apportion the teacher's measured API spend across its rows.
# Student SLM rows are GPU-time, costed separately via --gpu-hourly.
TEACHER_COST_FALLBACK_USD = 0.00013  # per call, from business_eval.csv / n_calls


@dataclass
class RunPaths:
    """Resolved file locations for one evaluation folder."""

    root: Path
    run_id: str

    @property
    def labels(self) -> Path:
        return self.root / "labels_by_cluster.csv"

    @property
    def latency(self) -> Path:
        return self.root / "latency_by_cluster.csv"

    @property
    def llm(self) -> Path:
        return self.root / "llm_by_cluster.csv"

    @property
    def nonllm(self) -> Path:
        return self.root / "nonllm_by_cluster.csv"

    @property
    def business(self) -> Path:
        return self.root / "business_eval.csv"

    def predictions(self, role: str) -> Path:
        return self.root / f"{role}_predictions.jsonl"


def read_csv(path: Path) -> list[dict]:
    """Read a CSV into dicts; missing file yields an empty list with a warning."""
    if not path.exists():
        logger.warning("missing %s -- affected columns will be blank", path.name)
        return []
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        logger.warning("missing %s", path.name)
        return []
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def to_float(value) -> str:
    """Normalise a metric cell to a plain float string, or '' if absent."""
    if value is None or value == "":
        return ""
    try:
        return repr(float(value))
    except (TypeError, ValueError):
        return ""


def index_by_key(rows: list[dict]) -> dict[tuple[str, str], dict]:
    """Index wide-format rows by their (cluster_id, prompt_id) join key."""
    return {(r["cluster_id"], r["prompt_id"]): r for r in rows}


def resolve_model_names(paths: RunPaths) -> dict[str, str]:
    """
    Recover the real model id for each role from the prediction JSONL files.

    labels_by_cluster.csv only says "teacher"/"baseline"/"finetuned", but the
    team CSV needs the actual model name, which the JSONL carries.
    """
    names: dict[str, str] = {}
    for role in ("teacher", "baseline", "finetuned"):
        preds = read_jsonl(paths.predictions(role))
        if preds and preds[0].get("model"):
            names[role] = preds[0]["model"]
        else:
            names[role] = f"UNKNOWN-{role}"
            logger.warning("could not resolve model name for role '%s'", role)
    return names


def load_prompts(config_path: Path | None) -> dict[str, str]:
    """Load the P1-P5 prompt text from the pipeline config, if available."""
    if config_path is None or not config_path.exists():
        logger.warning("no config found -- 'actual_prompt' will be blank")
        return {}
    if yaml is None:
        logger.warning("pyyaml not installed -- 'actual_prompt' will be blank")
        return {}
    with config_path.open(encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    prompts = cfg.get("prompts", {})
    system = (prompts.get("system") or "").strip()
    out = {}
    for pid in ("P1", "P2", "P3", "P4", "P5"):
        if pid in prompts:
            # Record the full prompt as sent: system preamble + user template.
            out[pid] = f"[SYSTEM] {system}\n\n[USER] {prompts[pid]}"
    return out


def teacher_cost_per_call(paths: RunPaths) -> float:
    """
    Per-call teacher API cost, read from business_eval.csv where possible.

    business_eval.csv reports a total spend and a total call count; dividing
    gives the per-row cost to attribute to each teacher prediction.
    """
    rows = read_csv(paths.business)
    metrics = {r["metric"]: r["value"] for r in rows}
    try:
        total = float(metrics["teacher_llm_estimated_cost_usd"])
        calls = float(metrics["label_gen_total_calls"])
        if calls > 0:
            return total / calls
    except (KeyError, TypeError, ValueError):
        pass
    logger.warning("falling back to default teacher cost per call")
    return TEACHER_COST_FALLBACK_USD


def build_rows(
    paths: RunPaths,
    prompts: dict[str, str],
    gpu_hourly: float,
    contributor: str,
) -> list[dict]:
    """Reshape one evaluation folder from wide to long format."""
    labels = read_csv(paths.labels)
    if not labels:
        logger.error("no labels_by_cluster.csv in %s -- skipping run", paths.root)
        return []

    latency = index_by_key(read_csv(paths.latency))
    llm = index_by_key(read_csv(paths.llm))
    nonllm = index_by_key(read_csv(paths.nonllm))

    model_names = resolve_model_names(paths)
    per_call_teacher = teacher_cost_per_call(paths)
    gpu_per_second = gpu_hourly / 3600.0

    rows: list[dict] = []
    for label_row in labels:
        key = (label_row["cluster_id"], label_row["prompt_id"])
        lat_row = latency.get(key, {})
        llm_row = llm.get(key, {})
        non_row = nonllm.get(key, {})

        for role in ("teacher", "baseline", "finetuned"):
            output = label_row.get(f"{role}_label", "")
            if not output:
                continue  # role not run for this cluster

            latency_s = to_float(lat_row.get(f"{role}_latency_s"))

            # Cost model: teacher is metered API spend; students are GPU
            # seconds x hourly rate. Both are estimates, flagged as such.
            if role == "teacher":
                cost = repr(per_call_teacher)
            elif latency_s and gpu_per_second:
                cost = repr(float(latency_s) * gpu_per_second)
            else:
                cost = ""

            rows.append(
                {
                    "model_name": model_names[role],
                    "model_owner": resolve_owner(model_names[role]),
                    "prompt_id": label_row["prompt_id"],
                    "actual_prompt": prompts.get(label_row["prompt_id"], ""),
                    # Ticket text is not retained in eval exports; see _README.
                    "input_to_model": "",
                    "output_of_model": output,
                    "latency_s": latency_s,
                    # This pipeline runs unbatched inference only.
                    "batch": "NO",
                    "batch_size": "1",
                    "faithfulness": to_float(llm_row.get(f"faithfulness_{role}")),
                    # Judge emits `equivalence`, the schema asks for `relevance`.
                    # Substituted here and flagged in `relevance_source`.
                    "relevance": to_float(llm_row.get(f"equivalence_{role}")),
                    "specificity": to_float(llm_row.get(f"specificity_{role}")),
                    "composite": to_float(llm_row.get(f"composite_{role}")),
                    "cosine_score": to_float(
                        non_row.get(f"cosine_sim_same_{role}")
                    ),
                    "rouge": to_float(non_row.get(f"rouge_l_same_{role}")),
                    "bertscore": to_float(
                        non_row.get(f"bertscore_f1_same_{role}")
                    ),
                    "estimated_cost_usd": cost,
                    "run_id": paths.run_id,
                    "cluster_id": label_row["cluster_id"],
                    "split": label_row.get("split", ""),
                    "model_role": role,
                    "relevance_source": (
                        "equivalence"
                        if llm_row.get(f"equivalence_{role}")
                        else ""
                    ),
                    "contributor": contributor,
                }
            )
    return rows


# ── Google Drive integration ──────────────────────────────────────────────────
# Everyone on the team already mounts Drive in Colab at this path, with the
# pipeline writing to outputs/{run_id}/evaluation/. So "auth" is just the Drive
# mount that already happens in the session setup notebook -- no service
# account, no credentials file, no API client. If the mount is missing we try
# to perform it, which is a no-op outside Colab.
DRIVE_ROOT = "/content/drive/MyDrive/slm-distillation"


def ensure_drive_mounted(root: Path) -> bool:
    """
    Make sure Drive is available, mounting it if we're in Colab and it isn't.

    Returns True if `root` exists afterwards. Outside Colab this just reports
    whether the path happens to exist (e.g. Drive for Desktop on a laptop).
    """
    if root.exists():
        return True
    try:
        from google.colab import drive  # type: ignore
    except ImportError:
        logger.error(
            "%s not found. In Colab, run the session setup notebook first; "
            "elsewhere pass --drive with the path to your synced Drive folder.",
            root,
        )
        return False
    logger.info("Drive not mounted -- mounting now (approve the popup)")
    drive.mount("/content/drive")
    if not root.exists():
        logger.error("%s still not found after mounting", root)
        return False
    return True


def discover_drive_runs(root: Path, latest: int = 0) -> list[RunPaths]:
    """
    Find every completed run under `root`/outputs/.

    The pipeline names run directories with a leading timestamp
    (e.g. 20260929_2353_Llama-3.2-3B-Instruct_ep5), so sorting by name sorts
    chronologically. Runs without a labels_by_cluster.csv are still in
    progress or failed, and are skipped.
    """
    if not ensure_drive_mounted(root):
        return []

    outputs = root / "outputs"
    if not outputs.is_dir():
        logger.error("no outputs/ folder under %s", root)
        return []

    runs = []
    for d in sorted(outputs.iterdir(), reverse=True):
        # Skip stray folders like "models"; real runs start with a timestamp.
        if not d.is_dir() or not d.name[0].isdigit():
            continue
        eval_dir = d / "evaluation"
        if not (eval_dir / "labels_by_cluster.csv").exists():
            logger.warning("skipping %s -- no labels_by_cluster.csv", d.name)
            continue
        runs.append(RunPaths(root=eval_dir, run_id=d.name))

    if latest > 0:
        runs = runs[:latest]
    logger.info("discovered %d run(s) under %s", len(runs), outputs)
    return runs


def merge_into_shared(new_rows: list[dict], shared: Path) -> list[dict]:
    """
    Merge rows into a shared team CSV.

    A run is identified by (run_id, contributor). Re-running the script for a
    run that is already in the file REPLACES that run's rows rather than
    duplicating them, so the command is safe to re-run. Other contributors'
    rows are always preserved untouched.
    """
    if not shared.exists():
        logger.info("creating new shared CSV at %s", shared)
        return new_rows

    with shared.open(newline="", encoding="utf-8") as fh:
        existing = list(csv.DictReader(fh))

    incoming_keys = {(r["run_id"], r["contributor"]) for r in new_rows}
    kept, replaced = [], 0
    for row in existing:
        if (row.get("run_id"), row.get("contributor")) in incoming_keys:
            replaced += 1
            continue
        kept.append(row)

    if replaced:
        logger.info("replacing %d existing row(s) for %d re-run(s)",
                    replaced, len(incoming_keys))
    logger.info("keeping %d row(s) from other runs/contributors", len(kept))

    # Normalise older files that predate a schema change.
    merged = kept + new_rows
    for row in merged:
        for col in HEADER:
            row.setdefault(col, "")
    return merged


def extract_zip(zip_path: Path, workdir: Path) -> Path:
    """Unpack a zip and return the evaluation/ folder inside it."""
    target = workdir / zip_path.stem
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(target)
    candidates = [p for p in target.rglob("labels_by_cluster.csv")]
    if not candidates:
        raise SystemExit(f"{zip_path.name}: no labels_by_cluster.csv inside")
    return candidates[0].parent


KNOWN_GAPS = """\
# Consolidated predictions -- known gaps

Generated by `analysis/consolidate.py`. One row per model x prompt x cluster.

## Columns 1-17 are the agreed team schema. Three caveats:

1. `input_to_model` is EMPTY.
   The evaluation exports do not retain the top-k ticket text sent to the
   model. Recoverable by re-running clustering + preprocessing with seed 42,
   which reproduces the same top-k ticket selection per cluster.

2. `relevance` holds the judge's EQUIVALENCE score.
   The judge rubric (judge_mode: "reference") rates Faithfulness, Specificity
   and Equivalence. The team schema asks for Relevance. These are different
   constructs -- equivalence is measured against a reference label, relevance
   is not. The substitution is recorded per-row in `relevance_source`.
   `composite` is the pipeline's own average and therefore also incorporates
   equivalence rather than relevance. Teams averaging a true relevance score
   will NOT be directly comparable on composite.

3. Quality metrics are SPARSE.
   faithfulness / relevance / specificity / composite / cosine / rouge /
   bertscore are only populated for clusters the LLM judge sampled
   (judge_llm.n_samples). Labels and latency cover every cluster. Expect
   blanks -- they mean "not measured", never "scored zero". Filter on
   non-empty `composite` before averaging.

## Provenance columns (18+) are additions, not part of the 17-column spec.
`run_id`, `cluster_id`, `split`, `model_role`, `relevance_source`,
`contributor`. They make multi-run merges and audits possible. Drop them if a
strict 17-column file is needed.

## Cost model
- Teacher rows: measured API spend / total calls, from business_eval.csv.
- Student rows: measured latency x (gpu_hourly / 3600). Default hourly rate is
  the AWS T4 on-demand rate; override with --gpu-hourly. These exclude
  training, storage, startup and idle time, so they are a LOWER BOUND on the
  true cost per label.

## Batching
This pipeline runs unbatched inference, so `batch`=NO and `batch_size`=1 on
every row. Runs that used batching must report latency as
(total batch latency / batch size) per the team spec.

## Row kinds
Rows carry a `row_kind` column once summary data has been imported:

* `prediction` -- one model's output for one cluster x prompt. Usable for
  every statistic.
* `summary` -- a MEAN over a whole run, imported by
  `analysis/import_summaries.py` from runs that only published aggregate
  numbers. Correct for reporting and ranking, but a mean has no spread, so
  these rows cannot support a CI, a paired test or a power calculation.
  `cross_model.py` excludes them from all tests and lists them separately.

Summary rows also carry `n_predictions` (where the source recorded it),
`source_path` and `notes`.

## Contributing from Colab
At the end of a run, in a notebook cell:

    !python analysis/consolidate.py --drive --contributor "Your Name" \\
        --merge-into /content/drive/MyDrive/slm-distillation/team_predictions.csv

This finds every completed run in your Drive outputs/ folder and merges them
into the shared CSV. It is safe to re-run: rows for a run you already
contributed are REPLACED, never duplicated, and other people's rows are never
touched. Add `--latest 1` to contribute only your newest run.
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Flatten evaluation outputs into the team's 17-column CSV."
    )
    parser.add_argument(
        "--eval-dir", action="append", default=[], type=Path,
        help="path to an evaluation/ folder (repeatable)",
    )
    parser.add_argument(
        "--zip", action="append", default=[], type=Path,
        help="path to a zipped evaluation export (repeatable)",
    )
    parser.add_argument(
        "-o", "--output", type=Path,
        default=Path("results/consolidated_predictions.csv"),
        help="output CSV path",
    )
    parser.add_argument(
        "--config", type=Path, default=Path("code/configs/phase1_config.yaml"),
        help="pipeline config, used to recover prompt text",
    )
    parser.add_argument(
        "--gpu-hourly", type=float, default=0.526,
        help="GPU $/hour for student cost estimates (default: AWS T4 on-demand)",
    )
    parser.add_argument(
        "--contributor", default="",
        help="your name, recorded in the contributor column",
    )
    parser.add_argument(
        "--drive", nargs="?", const=DRIVE_ROOT, default=None, metavar="ROOT",
        help="auto-discover every run under a Drive folder's outputs/ "
             f"(default root: {DRIVE_ROOT})",
    )
    parser.add_argument(
        "--latest", type=int, default=0, metavar="N",
        help="with --drive, use only the N most recent runs (0 = all)",
    )
    parser.add_argument(
        "--merge-into", type=Path, default=None, metavar="CSV",
        help="merge results into a shared CSV, replacing rows with the same "
             "(run_id, contributor) and keeping everyone else's",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if not args.eval_dir and not args.zip and args.drive is None:
        parser.error("provide at least one --eval-dir, --zip, or --drive")

    if args.drive is not None and not args.contributor:
        # Drive mode writes into a shared file, so rows must be attributable.
        parser.error("--drive requires --contributor \"Your Name\"")

    prompts = load_prompts(args.config)
    all_rows: list[dict] = []

    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(tmp)
        sources: list[RunPaths] = []

        for d in args.eval_dir:
            if not d.exists():
                logger.error("no such directory: %s", d)
                continue
            # Name the run after the parent folder, which is timestamped.
            sources.append(RunPaths(root=d, run_id=d.resolve().parent.name))

        for z in args.zip:
            if not z.exists():
                logger.error("no such file: %s", z)
                continue
            sources.append(RunPaths(root=extract_zip(z, workdir), run_id=z.stem))

        if args.drive is not None:
            sources.extend(discover_drive_runs(Path(args.drive), args.latest))

        for src in sources:
            rows = build_rows(src, prompts, args.gpu_hourly, args.contributor)
            logger.info("%s -> %d rows", src.run_id, len(rows))
            all_rows.extend(rows)

    if not all_rows:
        logger.error("no rows produced")
        return 1

    target = args.merge_into or args.output
    out_rows = all_rows
    if args.merge_into:
        out_rows = merge_into_shared(all_rows, args.merge_into)

    target.parent.mkdir(parents=True, exist_ok=True)
    # Write via a temp file and replace, so an interrupted run can never
    # truncate a shared CSV that holds other people's work.
    tmp_out = target.with_suffix(target.suffix + ".tmp")
    with tmp_out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=HEADER, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(out_rows)
    tmp_out.replace(target)

    readme = target.with_name(target.stem + "_README.md")
    readme.write_text(KNOWN_GAPS, encoding="utf-8")

    scored = sum(1 for r in out_rows if r.get("composite"))
    logger.info("wrote %s (%d rows, %d with judge scores)",
                target, len(out_rows), scored)
    logger.info("wrote %s", readme)
    if args.merge_into:
        people = sorted({r.get("contributor", "") for r in out_rows if r.get("contributor")})
        logger.info("shared CSV now covers %d run(s) from: %s",
                    len({r.get("run_id") for r in out_rows}),
                    ", ".join(people) or "(unattributed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
