"""
code/tools/build_17col_csv.py

Builds the 17-column raw results CSV requested by the Challenge Advisor
(one row per model x prompt x held-out cluster) from an EXISTING pipeline run.
No GPU is needed: it reads files the pipeline already wrote.

What it reads (inside --run-dir, e.g. outputs/20260914_0241_Llama-3.2-3B-Instruct_ep3):
    labeled_data.csv                          tickets + teacher labels
    evaluation/{teacher,baseline,finetuned}_predictions.jsonl
    evaluation/_cache/nonllm_{tag}.csv        cosine / ROUGE-L / BERTScore
    evaluation/_cache/latency_{tag}.csv       per (cluster, prompt) latency

Why it re-judges
----------------
The pipeline judge (a) only scores a random sample (n_samples), (b) uses
Equivalence instead of Relevance, and (c) gives the teacher a hardcoded 5/5/5.
The advisor asked for Faithfulness / Relevance / Specificity on EVERY row,
so this script runs a reference-free judge on all rows of all three models.
Judge answers are cached in judge_cache.jsonl, so reruns cost nothing.

Usage (from the repo's code/ folder)
------------------------------------
python tools/build_17col_csv.py \
    --run-dir  /content/drive/MyDrive/slm-distillation/outputs/20260914_0241_Llama-3.2-3B-Instruct_ep3 \
    --config   configs/phase1_config.yaml \
    --model-name "Llama-3.2-3B-Instruct" \
    --owner "Kubra Sag" \
    --cost-file ../experiments/cost_assumptions.json \
    --out ../experiments/llama3.2_3b/results/llama32_3b_17col.csv

Optional
--------
--latency-dirs DIR [DIR ...]  folders holding latency_{tag}.csv from repeated inference
                              runs; latency is averaged per row. If omitted, the run's
                              own evaluation/_cache is used (single measurement).
--skip-judge                  fill judge columns with NaN (dry run, no API calls).
--judge-model                 default claude-sonnet-4-6 (same judge Daksh used).
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

# Make "phase1" importable when run from code/ or from the repo root
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from phase1.data.schema import CLUSTER_ID, TICKET_RANK, TICKET_DETAILS  # noqa: E402
from phase1.prompts.templates import format_tickets_block  # noqa: E402

TAGS = ["baseline", "finetuned", "teacher"]

COLUMNS = [
    "Name of Model", "Model Owner", "Prompt ID", "Actual Prompt",
    "Input to the Model", "Output of the Model", "Latency", "Batch",
    "Batch Size", "Faithfulness", "Relevance", "Specificity", "Composite",
    "Cosine Score", "ROUGE", "BertScore", "Estimated/Approx Cost",
]
assert len(COLUMNS) == 17

JUDGE_DIMS = ("faithfulness", "relevance", "specificity")

JUDGE_PROMPT = """\
You are evaluating the quality of a label generated for a cluster of IT/HR/CX support tickets.

Below are the top support tickets from the cluster and the candidate label to evaluate.

Rate the CANDIDATE LABEL on these three dimensions, each on a scale of 1-5:
1. Faithfulness (1-5): Is everything in the label supported by the tickets (no invented details)?
2. Relevance (1-5): Does the label capture the dominant theme shared by these tickets?
3. Specificity (1-5): Is the label specific enough to distinguish this cluster from others (not too vague, not too narrow)?

Scoring guide:  5 = excellent  |  4 = good  |  3 = acceptable  |  2 = poor  |  1 = wrong

--- TICKETS ---
{tickets}

--- CANDIDATE LABEL ---
{candidate}

Respond ONLY with valid JSON (no markdown fences, no extra text):
{{"faithfulness": <int>, "relevance": <int>, "specificity": <int>, "reasoning": "<one sentence>"}}
"""


# ── Loading helpers ───────────────────────────────────────────────────────────

def read_jsonl(path: Path) -> pd.DataFrame:
    with open(path, encoding="utf-8") as f:
        return pd.DataFrame([json.loads(line) for line in f if line.strip()])


def load_nonllm(cache_dir: Path, tag: str) -> pd.DataFrame:
    path = cache_dir / f"nonllm_{tag}.csv"
    if not path.exists():
        print(f"  [warn] {path.name} not found, metric columns will be empty for {tag}")
        return pd.DataFrame(columns=["cluster_id", "prompt_id"])
    df = pd.read_csv(path)
    blob = df["nonllm_metrics"].apply(json.loads).apply(pd.Series)
    out = pd.concat([df[["cluster_id", "prompt_id"]], blob], axis=1)
    return out.rename(columns={
        "cosine_sim_same": "Cosine Score",
        "rouge_l_same": "ROUGE",
        "bertscore_f1_same": "BertScore",
    })[["cluster_id", "prompt_id", "Cosine Score", "ROUGE", "BertScore"]]


def load_latency(dirs: list[Path], tag: str) -> pd.DataFrame:
    """Average latency over every folder that has latency_{tag}.csv."""
    frames = []
    for d in dirs:
        p = d / f"latency_{tag}.csv"
        if p.exists():
            frames.append(pd.read_csv(p))
    if not frames:
        print(f"  [warn] no latency_{tag}.csv found, Latency will be empty for {tag}")
        return pd.DataFrame(columns=["cluster_id", "prompt_id", "Latency", "n_latency_runs"])
    all_runs = pd.concat(frames)
    agg = (all_runs.groupby(["cluster_id", "prompt_id"])["latency_s"]
           .agg(["mean", "count"]).reset_index())
    return agg.rename(columns={"mean": "Latency", "count": "n_latency_runs"})


def cluster_tickets(labeled_df: pd.DataFrame, k: int) -> dict[int, list[str]]:
    top = labeled_df[labeled_df[TICKET_RANK] <= k]
    return {
        int(cid): grp.sort_values(TICKET_RANK)[TICKET_DETAILS].tolist()
        for cid, grp in top.groupby(CLUSTER_ID)
    }


# ── Anthropic call helper ─────────────────────────────────────────────────────

def call_claude(client, **kwargs):
    """Call messages.create; if the SDK/model rejects temperature, retry without it."""
    try:
        return client.messages.create(**kwargs)
    except Exception as e:
        if "temperature" in str(e).lower() and "temperature" in kwargs:
            kwargs = {k: v for k, v in kwargs.items() if k != "temperature"}
            return client.messages.create(**kwargs)
        raise


# ── Judge ─────────────────────────────────────────────────────────────────────

def make_judge(model: str, cache_path: Path, sleep_s: float):
    import anthropic
    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
    cache = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                cache[r["key"]] = r["scores"]

    def judge(tickets_block: str, candidate: str) -> dict:
        key = f"{model}||{tickets_block}||{candidate}"
        if key in cache:
            return cache[key]
        prompt = JUDGE_PROMPT.format(tickets=tickets_block, candidate=candidate)
        scores = {d: None for d in JUDGE_DIMS}
        for attempt in range(4):
            try:
                resp = call_claude(
                    client, model=model, max_tokens=200, temperature=0.0,
                    messages=[{"role": "user", "content": prompt}],
                )
                raw = resp.content[0].text.strip().strip("`")
                raw = raw[raw.find("{"): raw.rfind("}") + 1]
                parsed = json.loads(raw)
                scores = {d: int(parsed[d]) for d in JUDGE_DIMS}
                break
            except Exception as e:  # network, rate limit, parse error
                print(f"    judge retry {attempt + 1}: {e}")
                time.sleep(2 ** attempt * 2)
        cache[key] = scores
        with open(cache_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "scores": scores}) + "\n")
        time.sleep(sleep_s)
        return scores

    return judge


# ── Teacher re-run ────────────────────────────────────────────────────────────
# In the pipeline the teacher's "prediction" IS its own reference label, so its
# cosine / ROUGE / BERTScore are trivially 1.0. To get meaningful numbers (and a
# real inference latency), we call the teacher again on the same inputs and
# compare the NEW output with the reference label, exactly like the SLMs.

def teacher_rerun(cfg, pairs, tickets_by_cluster, cache_path: Path) -> pd.DataFrame:
    import anthropic
    from phase1.prompts.templates import build_messages
    client = anthropic.Anthropic()
    tcfg = cfg["teacher_llm"]
    done = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[(r["cluster_id"], r["prompt_id"])] = r
    rows = []
    for cid, pid in pairs:
        if (cid, pid) not in done:
            msgs = build_messages(pid, tickets_by_cluster.get(cid, []), cfg, cfg["dataset"]["domain"])
            system = msgs[0]["content"]
            t0 = time.time()
            resp = call_claude(client, model=tcfg["model"], max_tokens=tcfg.get("max_tokens", 60),
                               temperature=tcfg.get("temperature", 0.3), system=system,
                               messages=[m for m in msgs if m["role"] != "system"])
            latency = time.time() - t0
            usage = getattr(resp, "usage", None)
            rec = {"cluster_id": cid, "prompt_id": pid,
                   "generated_label": resp.content[0].text.strip(),
                   "Latency": latency,
                   "input_tokens": getattr(usage, "input_tokens", None),
                   "output_tokens": getattr(usage, "output_tokens", None)}
            with open(cache_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            done[(cid, pid)] = rec
            time.sleep(tcfg.get("sleep_between_calls", 1.0))
        rows.append(done[(cid, pid)])
    return pd.DataFrame(rows)


def similarity_metrics(cfg, gens: list[str], refs: list[str]) -> pd.DataFrame:
    """Cosine (same embedding model as the pipeline), ROUGE-L F1 and BERTScore F1."""
    from rouge_score import rouge_scorer
    from sentence_transformers import SentenceTransformer, util
    ev = cfg["evaluation"]
    emb = SentenceTransformer(ev["embedding_model"])
    a = emb.encode(gens, convert_to_tensor=True)
    b = emb.encode(refs, convert_to_tensor=True)
    cos = [float(util.cos_sim(a[i], b[i]).item()) for i in range(len(gens))]
    rs = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    rouge = [rs.score(r, g)["rougeL"].fmeasure for g, r in zip(gens, refs)]
    try:
        from bert_score import score as bscore
        _, _, f1 = bscore(gens, refs, model_type=ev["bertscore_model"], verbose=False)
        bert = [float(x) for x in f1]
    except Exception as e:
        print(f"  [warn] BERTScore failed ({e}); column left empty")
        bert = [float("nan")] * len(gens)
    return pd.DataFrame({"Cosine Score": cos, "ROUGE": rouge, "BertScore": bert})


# ── Cost ──────────────────────────────────────────────────────────────────────

def est_tokens(text: str) -> int:
    """Rough token estimate: about 4 characters per token for English text."""
    return max(1, round(len(text) / 4))


def slm_cost(latency_s: float, cost: dict) -> float:
    """GPU seconds actually used, priced at the hourly rate, scaled by utilization."""
    if pd.isna(latency_s):
        return float("nan")
    return latency_s * cost["slm_gpu_usd_per_hour"] / 3600 / cost["slm_gpu_utilization"]


def teacher_cost(system: str, user: str, output: str, cost: dict,
                 tin: int | None = None, tout: int | None = None) -> float:
    """Uses the API's real token counts when given, else a characters/4 estimate."""
    rates = cost["teacher_usd_per_1m_tokens"]
    if tin is None or pd.isna(tin):
        tin = est_tokens(system) + est_tokens(user)
    if tout is None or pd.isna(tout):
        tout = est_tokens(output)
    return (tin * rates["input"] + tout * rates["output"]) / 1_000_000


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--owner", required=True)
    ap.add_argument("--cost-file", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--latency-dirs", nargs="*", type=Path, default=[])
    ap.add_argument("--judge-model", default="claude-sonnet-4-6")
    ap.add_argument("--skip-judge", action="store_true")
    ap.add_argument("--no-teacher-rerun", action="store_true",
                    help="do not call the teacher again; its similarity columns are then left empty")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    cost = json.loads(args.cost_file.read_text())
    k = cfg["top_k"]
    system_prompt = cfg["prompts"]["system"].strip()
    teacher_id = cfg["teacher_llm"]["model"]

    run_dir = args.run_dir
    eval_dir = run_dir / "evaluation"
    cache_dir = eval_dir / "_cache"
    labeled_df = pd.read_csv(run_dir / "labeled_data.csv")
    tickets_by_cluster = cluster_tickets(labeled_df, k)

    names = {
        "baseline": f"{args.model_name} (baseline SLM)",
        "finetuned": f"{args.model_name} (fine-tuned SLM)",
        "teacher": f"{teacher_id} (teacher LLM)",
    }

    judge = None
    if not args.skip_judge or not args.no_teacher_rerun:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            sys.exit("ANTHROPIC_API_KEY is not set. Set it, or use --skip-judge --no-teacher-rerun.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if not args.skip_judge:
        judge = make_judge(args.judge_model, args.out.parent / "judge_cache.jsonl",
                           cfg["teacher_llm"].get("sleep_between_calls", 1.0))

    rows = []
    for tag in TAGS:
        preds_path = eval_dir / f"{tag}_predictions.jsonl"
        if not preds_path.exists():
            print(f"  [warn] {preds_path.name} missing, skipping {tag}")
            continue
        preds = read_jsonl(preds_path)
        if tag == "teacher":
            refs = preds.set_index(["cluster_id", "prompt_id"])["generated_label"]
            if args.no_teacher_rerun:
                # pipeline compares the teacher with itself: similarity is meaningless
                preds["Cosine Score"] = preds["ROUGE"] = preds["BertScore"] = float("nan")
                preds = preds.merge(load_latency(args.latency_dirs or [cache_dir], tag),
                                    on=["cluster_id", "prompt_id"], how="left")
            else:
                pairs = list(zip(preds["cluster_id"].astype(int), preds["prompt_id"]))
                rerun = teacher_rerun(cfg, pairs, tickets_by_cluster,
                                      args.out.parent / "teacher_rerun_cache.jsonl")
                ref_list = [refs[(c, p)] for c, p in zip(rerun["cluster_id"], rerun["prompt_id"])]
                sims = similarity_metrics(cfg, rerun["generated_label"].tolist(), ref_list)
                preds = pd.concat([rerun.reset_index(drop=True), sims], axis=1)
        else:
            preds = preds.merge(load_nonllm(cache_dir, tag), on=["cluster_id", "prompt_id"], how="left")
            preds = preds.merge(load_latency(args.latency_dirs or [cache_dir], tag),
                                on=["cluster_id", "prompt_id"], how="left")
        print(f"[{tag}] {len(preds)} rows")

        for i, r in preds.sort_values(["cluster_id", "prompt_id"]).iterrows():
            cid, pid = int(r["cluster_id"]), r["prompt_id"]
            tickets_block = format_tickets_block(tickets_by_cluster.get(cid, []))
            template = cfg["prompts"][pid].strip()
            output = str(r["generated_label"])

            if judge:
                s = judge(tickets_block, output)
            else:
                s = {d: None for d in JUDGE_DIMS}
            vals = [s[d] for d in JUDGE_DIMS]
            composite = sum(vals) / 3 if all(v is not None for v in vals) else None

            if tag == "teacher":
                user_filled = template.replace("{tickets}", tickets_block)
                est_cost = teacher_cost(system_prompt, user_filled, output, cost,
                                        r.get("input_tokens"), r.get("output_tokens"))
            else:
                est_cost = slm_cost(r.get("Latency"), cost)

            rows.append({
                "Cluster ID": cid,  # helper column for paired statistical tests
                "Name of Model": names[tag],
                "Model Owner": args.owner,
                "Prompt ID": pid,
                "Actual Prompt": f"[SYSTEM] {system_prompt}\n[USER] {template}",
                "Input to the Model": tickets_block,
                "Output of the Model": output,
                "Latency": r.get("Latency"),
                "Batch": "NO",
                "Batch Size": 1,
                "Faithfulness": s["faithfulness"],
                "Relevance": s["relevance"],
                "Specificity": s["specificity"],
                "Composite": composite,
                "Cosine Score": r.get("Cosine Score"),
                "ROUGE": r.get("ROUGE"),
                "BertScore": r.get("BertScore"),
                "Estimated/Approx Cost": est_cost,
            })

    df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df[COLUMNS].to_csv(args.out, index=False)                       # exactly 17 columns
    with_ids = args.out.with_name(args.out.stem + "_with_cluster_id.csv")
    df[["Cluster ID"] + COLUMNS].to_csv(with_ids, index=False)      # for stats

    summary = (df.groupby("Name of Model")[
        ["Faithfulness", "Relevance", "Specificity", "Composite",
         "Cosine Score", "ROUGE", "BertScore", "Latency", "Estimated/Approx Cost"]]
        .mean(numeric_only=True))
    summary["Cost per 1000 labels (USD)"] = summary["Estimated/Approx Cost"] * 1000
    summary_path = args.out.with_name(args.out.stem + "_summary.csv")
    summary.round(4).to_csv(summary_path)

    print(f"\nWrote {len(df)} rows x {len(COLUMNS)} columns -> {args.out}")
    print(f"Wrote {with_ids.name} and {summary_path.name}")
    print(summary.round(4).T.to_string())


if __name__ == "__main__":
    main()
