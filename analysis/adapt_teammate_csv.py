"""
analysis/adapt_teammate_csv.py

Convert a teammate's already-flat prediction CSV into the canonical schema
used by `consolidate.py`, so every model family lands in one file.

`consolidate.py` reshapes the *pipeline's own* wide evaluation outputs. This
script handles the other case: a teammate who already exported one row per
prediction, but with their own column names (e.g. "Composite" vs "composite",
"Anonymous Cluster" vs "cluster_id").

Column names are matched case-insensitively and ignoring spaces/underscores,
so "Batch Size", "batch_size" and "BatchSize" all resolve to the same field.

Usage
-----
    # From a file
    python analysis/adapt_teammate_csv.py --csv theirs.csv \\
        --run-id qwen25_3b_pilot --contributor "DK" \\
        --merge-into results/consolidated_predictions.csv

    # Straight out of a teammate's branch, no checkout needed
    git show origin/btt_dk:experiments/qwen25_3b/results/anonymized_prediction_metrics.csv \\
      | python analysis/adapt_teammate_csv.py --stdin \\
        --run-id qwen25_3b_pilot --contributor "DK" \\
        --merge-into results/consolidated_predictions.csv

Model role
----------
Each row's role (teacher / baseline / finetuned) is inferred from its model
name: a name containing "teacher", "claude", "gpt" or "haiku" is the teacher,
one containing "fine" or "tuned" is fine-tuned, anything else is baseline.
Override with --role-map when a teammate's naming does not fit.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from consolidate import (  # noqa: E402
    HEADER,
    merge_into_shared,
    resolve_owner,
)

# Canonical field -> the aliases a teammate might have used. Matching is done
# on a normalised key (lowercase, no spaces/underscores), so only genuinely
# different wordings need listing here.
ALIASES = {
    "model_name": ["model", "modelname", "name of model"],
    "model_owner": ["modelowner", "owner"],
    "prompt_id": ["promptid", "prompt"],
    "actual_prompt": ["actualprompt", "prompttext"],
    "input_to_model": ["inputtothemodel", "input", "inputtomodel"],
    "output_of_model": ["outputofthemodel", "output", "outputofmodel",
                        "generatedlabel", "label"],
    "latency_s": ["latency", "latencys", "latencyseconds"],
    "batch": ["batch", "batched", "batchyesno"],
    "batch_size": ["batchsize"],
    "faithfulness": ["faithfulness"],
    "relevance": ["relevance"],
    "specificity": ["specificity"],
    "composite": ["composite", "compositescore"],
    "cosine_score": ["cosinescore", "cosine", "cosinesim",
                     "cosinesimilarity", "cosinesimsame"],
    "rouge": ["rouge", "rougel", "rougelsame", "rougescore"],
    "bertscore": ["bertscore", "bertscoref1", "bertscoref1same"],
    "estimated_cost_usd": ["estimatedapproxcost", "estimatedcost", "cost",
                           "estimatedcostusd", "approxcost"],
    "cluster_id": ["clusterid", "anonymouscluster", "cluster"],
    "split": ["split"],
}


def norm(name: str) -> str:
    """Normalise a header for matching: lowercase, alphanumerics only."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


def build_colmap(fieldnames: list[str]) -> dict[str, str]:
    """Map canonical field -> the teammate's actual column name."""
    lookup = {norm(f): f for f in fieldnames}
    colmap = {}
    for canon, aliases in ALIASES.items():
        for cand in [canon] + aliases:
            hit = lookup.get(norm(cand))
            if hit:
                colmap[canon] = hit
                break
    return colmap


def infer_role(model_name: str, role_map: dict[str, str]) -> str:
    """Classify a model name into teacher / baseline / finetuned."""
    low = model_name.lower()
    for pattern, role in role_map.items():
        if pattern.lower() in low:
            return role
    if any(k in low for k in ("teacher", "claude", "haiku", "gpt-", "sonnet")):
        return "teacher"
    if any(k in low for k in ("fine-tuned", "finetuned", "fine tuned",
                              "fine_tuned", "tuned", "lora", "sft")):
        return "finetuned"
    return "baseline"


def clean_model_name(model_name: str) -> str:
    """
    Strip role words from a display name so baseline and fine-tuned share one
    model identity, matching how consolidate.py records them.

    "Qwen fine-tuned" and "Qwen baseline" both become "Qwen"; the distinction
    lives in model_role.
    """
    out = re.sub(
        r"\b(baseline|fine[-_ ]?tuned|finetuned|teacher|tuned)\b",
        "", model_name, flags=re.I,
    )
    return re.sub(r"\s{2,}", " ", out).strip(" -_") or model_name


def adapt(
    rows: list[dict],
    run_id: str,
    contributor: str,
    default_split: str,
    role_map: dict[str, str],
    model_override: str | None,
) -> list[dict]:
    if not rows:
        return []
    colmap = build_colmap(list(rows[0].keys()))

    required = {"model_name", "prompt_id", "composite"}
    missing = required - colmap.keys()
    if missing:
        sys.exit(
            f"could not find column(s) for: {', '.join(sorted(missing))}\n"
            f"columns present: {', '.join(rows[0].keys())}\n"
            "Add the teammate's spelling to ALIASES in this file."
        )

    def get(row: dict, field: str, default: str = "") -> str:
        col = colmap.get(field)
        return (row.get(col, default) if col else default) or default

    out = []
    for row in rows:
        raw_model = get(row, "model_name")
        role = infer_role(raw_model, role_map)
        # --model names the STUDENT. The teacher is a different model, so
        # renaming it too would label the teacher's rows as the student.
        if model_override and role != "teacher":
            model = model_override
        else:
            model = clean_model_name(raw_model)

        record = {k: "" for k in HEADER}
        record.update({
            "model_name": model,
            "model_owner": get(row, "model_owner") or resolve_owner(model),
            "prompt_id": get(row, "prompt_id"),
            "actual_prompt": get(row, "actual_prompt"),
            "input_to_model": get(row, "input_to_model"),
            "output_of_model": get(row, "output_of_model"),
            "latency_s": get(row, "latency_s"),
            "batch": get(row, "batch", "NO"),
            "batch_size": get(row, "batch_size", "1"),
            "faithfulness": get(row, "faithfulness"),
            "relevance": get(row, "relevance"),
            "specificity": get(row, "specificity"),
            "composite": get(row, "composite"),
            "cosine_score": get(row, "cosine_score"),
            "rouge": get(row, "rouge"),
            "bertscore": get(row, "bertscore"),
            "estimated_cost_usd": get(row, "estimated_cost_usd"),
            "run_id": run_id,
            "cluster_id": get(row, "cluster_id"),
            "split": get(row, "split", default_split),
            "model_role": role,
            # This teammate's own rubric produced the relevance column, so it
            # is a real relevance score rather than a substituted equivalence
            # one. Recorded so the two can be told apart later.
            "relevance_source": "native" if get(row, "relevance") else "",
            "contributor": contributor,
        })
        out.append(record)
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Adapt a teammate's flat prediction CSV to the team schema."
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--csv", type=Path, help="input CSV path")
    src.add_argument("--stdin", action="store_true", help="read CSV from stdin")
    p.add_argument("--run-id", required=True,
                   help="identifier for this run in the merged CSV")
    p.add_argument("--contributor", required=True,
                   help="whose run this is")
    p.add_argument("--split", default="test",
                   help="split to record when the CSV has no split column")
    p.add_argument("--model", default=None,
                   help="full model id for the STUDENT rows (baseline and "
                        "fine-tuned); teacher rows keep their own name")
    p.add_argument(
        "--role-map", action="append", default=[], metavar="SUBSTR=ROLE",
        help="force a role for model names containing SUBSTR, e.g. "
             "'pilot=finetuned' (repeatable)",
    )
    p.add_argument("-o", "--output", type=Path, default=None,
                   help="write adapted rows to this CSV")
    p.add_argument("--merge-into", type=Path, default=None,
                   help="merge into an existing consolidated CSV")
    args = p.parse_args(argv)

    if not args.output and not args.merge_into:
        p.error("provide --output or --merge-into")

    role_map = {}
    for item in args.role_map:
        if "=" not in item:
            p.error(f"--role-map needs SUBSTR=ROLE, got '{item}'")
        key, val = item.split("=", 1)
        if val not in ("teacher", "baseline", "finetuned"):
            p.error(f"role must be teacher/baseline/finetuned, got '{val}'")
        role_map[key] = val

    if args.stdin:
        rows = list(csv.DictReader(sys.stdin))
    else:
        if not args.csv.exists():
            sys.exit(f"no such CSV: {args.csv}")
        with args.csv.open(newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))

    adapted = adapt(rows, args.run_id, args.contributor, args.split,
                    role_map, args.model)
    if not adapted:
        sys.exit("no rows adapted")

    counts: dict[str, int] = {}
    for r in adapted:
        counts[r["model_role"]] = counts.get(r["model_role"], 0) + 1
    print(f"adapted {len(adapted)} rows: "
          + ", ".join(f"{v} {k}" for k, v in sorted(counts.items())),
          file=sys.stderr)

    target = args.merge_into or args.output
    out_rows = merge_into_shared(adapted, args.merge_into) if args.merge_into \
        else adapted

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=HEADER, extrasaction="ignore")
        w.writeheader()
        w.writerows(out_rows)
    tmp.replace(target)
    print(f"wrote {target} ({len(out_rows)} rows)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
