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
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if not args.eval_dir and not args.zip:
        parser.error("provide at least one --eval-dir or --zip")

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

        for src in sources:
            rows = build_rows(src, prompts, args.gpu_hourly, args.contributor)
            logger.info("%s -> %d rows", src.run_id, len(rows))
            all_rows.extend(rows)

    if not all_rows:
        logger.error("no rows produced")
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=HEADER)
        writer.writeheader()
        writer.writerows(all_rows)

    readme = args.output.with_name(args.output.stem + "_README.md")
    readme.write_text(KNOWN_GAPS, encoding="utf-8")

    scored = sum(1 for r in all_rows if r["composite"])
    logger.info("wrote %s (%d rows, %d with judge scores)",
                args.output, len(all_rows), scored)
    logger.info("wrote %s", readme)
    return 0


if __name__ == "__main__":
    sys.exit(main())
