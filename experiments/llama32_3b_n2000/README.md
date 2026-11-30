# Llama-3.2-3B with 2,000 Tickets. Data Size, Epochs and Learning Rate

**Break Through Tech AI | Automation Anywhere 1A | Owner Kubra Sag**

This folder compares a baseline Llama-3.2-3B-Instruct, a QLoRA fine-tuned Llama-3.2-3B-Instruct and the Claude Haiku 4.5 teacher on customer-support theme labeling. It reports label quality, latency and cost, and it tests three training settings on the same held-out test set.

## Research Questions

1. Does fine-tuning on 2,000 tickets give a statistically significant quality gain over the baseline SLM?
2. How close does the fine-tuned 3B model get to the teacher, and at what cost?
3. Do more epochs (3 vs 5) or a lower learning rate (2e-4 vs 1e-4) change the result?

## Setup

| Item | Value |
|---|---|
| Dataset | Bitext customer support, 2,000 tickets sampled (`n_samples: 2000`) |
| Clusters | 74 clusters (1,886 tickets after HDBSCAN noise removal) |
| Cluster split | 51 train, 11 validation, 12 test (split at cluster level) |
| Prompts | 5 prompt variants (P1 to P5), top 10 tickets per cluster |
| Training examples | 255 |
| Test predictions per model | 60 (12 clusters x 5 prompts) |
| Student | `meta-llama/Llama-3.2-3B-Instruct`, 4-bit QLoRA (Unsloth) |
| LoRA | r 16, alpha 16, dropout 0.05, all linear layers |
| Batch | 4 per device x 4 gradient accumulation (effective 16) |
| Teacher | Claude Haiku 4.5 |
| Judge | Claude Sonnet 4.6, reference free, all 180 rows per run |
| Hardware | Google Colab, NVIDIA T4 (16 GB) |

Runs B and C reuse the clusters and teacher labels of Run A, so all three runs share the same 60 test items.

## Runs

| Run | Epochs | Learning rate | Run ID | Fine-tuning time |
|---|---:|---:|---|---:|
| A | 3 | 2e-4 | `20261111_0147_Llama-3.2-3B-Instruct_ep3` | 6.0 min |
| B | 5 | 2e-4 | `20261129_0018_Llama-3.2-3B-Instruct_ep5` | 8.4 min |
| C | 3 | 1e-4 | `20261129_2249_Llama-3.2-3B-Instruct_ep3` | 4.8 min |

Each run changes only one setting compared with Run A.

## Results (Run A, 60 test predictions per model)

| Metric | Baseline SLM | Fine-tuned SLM | Claude teacher |
|---|---:|---:|---:|
| Faithfulness | 4.37 | 4.67 | 4.82 |
| Relevance | 4.52 | 4.90 | 4.98 |
| Specificity | 3.68 | 4.07 | 4.37 |
| **Composite / 5** | **4.19** | **4.54** | **4.72** |
| Cosine similarity | 0.687 | 0.796 | 0.866 |
| ROUGE-L F1 | 0.401 | 0.504 | 0.680 |
| BERTScore F1 | 0.888 | 0.917 | 0.944 |
| Mean latency (s per label) | 0.458 | 0.444 | 0.615 |
| Est. USD per 1,000 labels | 0.067 | 0.065 | 0.329 |

## Statistical Tests (paired Wilcoxon signed rank, 60 pairs)

**Fine-tuned vs baseline (Run A)**

| Metric | Difference | p value | Significant |
|---|---:|---:|---|
| Composite | +0.36 | 0.005 | yes |
| Relevance | +0.38 | 0.002 | yes |
| Specificity | +0.38 | 0.006 | yes |
| Faithfulness | +0.30 | 0.167 | no |
| Cosine, ROUGE-L, BERTScore | all higher | < 0.002 | yes |
| Latency | -0.013 s | 0.230 | no |

**Fine-tuned vs teacher (Run A)**

| Metric | Gap to teacher | p value | Significant |
|---|---:|---:|---|
| Relevance | 0.08 | 0.250 | no |
| Faithfulness | 0.15 | 0.164 | no |
| Specificity | 0.30 | 0.0005 | yes |
| Composite | 0.18 | 0.005 | yes |

**Training settings (fine-tuned model, same 60 items)**

| Comparison | Composite | p value | Other significant changes |
|---|---|---:|---|
| A (3 ep) vs B (5 ep) | 4.54 vs 4.52 | 0.45 | BERTScore +0.011 (p 0.01) |
| A (lr 2e-4) vs C (lr 1e-4) | 4.54 vs 4.49 | 0.51 | Cosine -0.028 (p 0.04) |

As a control, the unchanged baseline model was compared across runs. Its judge and similarity scores show no significant difference, which confirms the shared test set. Its composite still moves by about 0.04 between runs, which is the noise level of the judge.

## Key Findings

1. Fine-tuning on 2,000 tickets improved the composite score from 4.19 to 4.54 (p = 0.005).
2. On faithfulness and relevance the fine-tuned model was not significantly different from the teacher. Specificity is the remaining gap.
3. The fine-tuned model was about 5 times cheaper per label than the teacher and about 1.4 times faster.
4. Fine-tuning did not slow down inference (p = 0.23).
5. Five epochs and a lower learning rate gave no significant quality change. The default settings (3 epochs, 2e-4) are enough.
6. In the team's 500-ticket runs the fine-tuning gain was not significant (n = 20). With 2,000 tickets it became significant (n = 60). Data size appears to matter more than epochs or learning rate.

## Limitations

- The 60 test items come from 12 clusters, so they are not fully independent. `results/cluster_level_tests.csv` repeats the main tests on 12 cluster means as a robustness check.
- About 30 tests were run in total. The main results (p 0.005 and lower) are far below 0.05, but borderline results such as p 0.04 should be read with care.
- The SDK rejected the `temperature` setting, so the teacher and the judge ran with default sampling. This adds random noise of about 0.04 to judge scores.
- Latency differences between runs are not reliable. The unchanged baseline also became faster in Run C (p 0.01), so these changes come from the Colab session. Only latency within the same run is compared.
- In Run A the teacher was called again on the test inputs to get meaningful similarity scores and latency. In Runs B and C the teacher rows use the original reference labels, so their similarity columns are empty.
- Epochs, learning rate and data size were not fully tuned. A wider sweep and a 4,000-ticket run are future work.

## Cost Assumptions

See `configs/cost_assumptions.json`. The SLM cost uses an Azure NC4as T4 v3 GPU at 0.53 USD per hour with 100 percent utilization, applied to the measured latency. The teacher cost uses Claude Haiku 4.5 prices (1 USD input and 5 USD output per million tokens) and the real token counts returned by the API in Run A.

## Folder Structure

```
llama32_3b_n2000/
├── README.md
├── configs/
│   ├── cost_assumptions.json
│   └── run_settings.json
├── results/
│   ├── runA/  runB/  runC/          17-column CSVs, summaries, per-run stats
│   ├── three_run_summary.csv
│   ├── runA_vs_runB_paired_test.csv
│   ├── runA_vs_runC_paired_test.csv
│   └── cluster_level_tests.csv
└── training/
    └── runA/  runB/  runC/          training summaries from each run
```

The code that builds the 17-column CSV and the tests is in `code/tools/build_17col_csv.py` and `code/tools/stats_tests.py`.
