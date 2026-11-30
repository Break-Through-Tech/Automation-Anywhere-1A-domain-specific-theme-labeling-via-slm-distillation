# Consolidated CSV — what's in, what's missing, what I need from you

**Status:** the consolidation is built and running. **350 rows, 2 model
families in so far** (Llama-3.2-3B ×2 runs, Qwen2.5-3B). Everything below is
either already automated or a small, specific ask.

You do **not** need to reformat anything or fill in a spreadsheet by hand.

---

## 1. If your results are already committed to your branch

I can pull them in myself — just reply with the branch name and the path, and
I'll run the adapter. That's how Qwen2.5-3B got in:

```bash
git show origin/btt_dk:experiments/qwen25_3b/results/anonymized_prediction_metrics.csv \
  | python analysis/adapt_teammate_csv.py --stdin \
    --run-id qwen25_3b_pilot --contributor "DK" \
    --model "Qwen/Qwen2.5-3B-Instruct" \
    --merge-into results/consolidated_predictions.csv
```

Column names don't need to match. The adapter matches case-insensitively and
ignores spaces/underscores, so `Batch Size`, `batch_size` and `BatchSize` all
resolve to the same field, and it infers teacher/baseline/fine-tuned from your
model names.

## 2. If you're running in Colab

One line at the end of your run:

```python
!python analysis/consolidate.py --drive --contributor "Your Name" \
    --merge-into /content/drive/MyDrive/slm-distillation/team_predictions.csv
```

It finds every completed run in your Drive `outputs/` folder automatically.
Safe to re-run — re-processing a run **replaces** its rows rather than
duplicating them, and never touches anyone else's.

---

## 3. What I actually need — three specific things

### a) Per-prediction files, not summary means

**This is the blocker.** `metrics_summary.csv` and `judge_summary.csv` contain
means only. You cannot compute a confidence interval, a significance test or a
power analysis from a mean, so a run that only has summary files **cannot go
into the analysis at all**.

What I need instead, written by `combine.py` into your run's `evaluation/`
folder:

- `llm_by_cluster.csv`
- `nonllm_by_cluster.csv`
- `latency_by_cluster.csv`
- `labels_by_cluster.csv`

Note `*.csv` is in `.gitignore`, so these need `git add -f` to commit.

> **Phi-3.5 is currently stuck here.** `btt_setup_hn` has the summary files but
> no per-prediction files, so Phi can't join the comparison. Those numbers
> show fine-tuning making quality slightly *worse* (3.85 → 3.77 composite),
> which is a genuinely interesting result and worth recovering — if the run
> directory still exists, the per-cluster files should be in it.

### b) The label text column

If you export your own CSV, please include the generated label
(`output_of_model`). Without it we can't compute per-word latency, and that
turns out to matter — see §4.

The Qwen2.5-3B export is missing this, so it can't join the latency
comparison. If re-exporting is hard, your mean tokens-per-label would be
enough.

### c) Confirm which judge rubric you used

**Please actually check this rather than assuming — it's the one thing that
can silently invalidate the cross-model table.**

The composite is an average of three judge scores, but we have not all used
the same three:

| Rubric | Dimensions |
|---|---|
| `judge_mode: "reference"` | Faithfulness, **Equivalence**, Specificity |
| Relevance-based | Faithfulness, **Relevance**, Specificity |

Equivalence is scored against a reference label; relevance is not. They are
different constructs, so **composites built from different rubrics are not
comparable**, even though the column has the same name in both.

So far: Llama runs used equivalence (substituted into the relevance column and
flagged per-row as `relevance_source=equivalence`); Qwen2.5-3B used a native
relevance score (`relevance_source=native`). Nothing is lost either way — I
just need to know which, per run, so the presentation doesn't compare two
different things.

---

## 4. Two findings from the merge worth knowing before you build slides

### The latency contradiction is resolved

We've been reporting fine-tuning as both faster (Llama) and slower
(Qwen2.5-1.5B, Phi-3.5). Normalising by output length explains it:

| Run | Per **label** | Per **word** | Label length change |
|---|---|---|---|
| Llama run A | **1.21×** faster | **0.95×** | −1.70 words |
| Llama run B | **1.19×** faster | **1.03×** | −1.00 words |

Fine-tuned Llama isn't faster — it's the same speed per word and just more
concise. Qwen2.5-1.5B's fine-tuned model got *longer* (6.0 → 8.3 tokens) and
so looked slower. One mechanism, opposite directions.

**Implication:** report **seconds per token/word** for any cross-model latency
claim. Seconds-per-label confounds model speed with verbosity.

### Our 4-cluster confidence intervals are not trustworthy

With only 4 test clusters, the cluster bootstrap resamples 4 numbers. In our
own data a **+0.150** gain came out "significant" while a larger **+0.350** did
not, purely because one cluster happened to be an outlier.

The analysis script now marks any CI from fewer than 10 clusters as
`unreliable`. **Please don't put a 4-cluster CI on a slide as a significance
result** — it's the question most likely to sink the Q&A. Report the gain and
the sample size needed to detect it instead.

---

## 5. How to regenerate everything

```bash
# Rebuild the consolidated CSV
python analysis/consolidate.py --zip <your-export>.zip --contributor "Name"

# Run the cross-model analysis (the 4 advisor questions)
python analysis/cross_model.py --split test --markdown analysis/CROSS_MODEL_FINDINGS.md
```

Current output: [`analysis/CROSS_MODEL_FINDINGS.md`](CROSS_MODEL_FINDINGS.md)

**Still open:** batch-size analysis has no data — the Gemma 3 4B batched sweep
(batch 1/2/4/8/16) is the only batched run anyone has, and it isn't in the CSV
yet. That's the cleanest result we have as a team (5.1× throughput, 98.8%
identical predictions), so it's worth getting in.
