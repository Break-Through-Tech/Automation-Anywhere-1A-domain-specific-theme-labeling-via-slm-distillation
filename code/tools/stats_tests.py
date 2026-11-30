"""
code/tools/stats_tests.py

Paired statistical tests on the *_with_cluster_id.csv written by build_17col_csv.py.

Why paired tests: every model labels the SAME (cluster, prompt) items, so we compare
each item with itself across models instead of comparing two independent groups.
  - 2 models  -> Wilcoxon signed-rank test (non-parametric paired test; judge scores are
                 1-5 integers, so we do not assume a normal distribution)
  - 3 models  -> Friedman test (the multi-group version of the same idea)

Usage:
python tools/stats_tests.py ../experiments/llama3.2_3b/results/llama32_3b_17col_with_cluster_id.csv
"""

import sys
import warnings
from itertools import combinations

import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

warnings.filterwarnings("ignore", category=RuntimeWarning)

METRICS = ["Composite", "Faithfulness", "Relevance", "Specificity",
           "Cosine Score", "ROUGE", "BertScore", "Latency"]


def main(path: str) -> None:
    df = pd.read_csv(path)
    models = list(df["Name of Model"].unique())
    rows = []
    for metric in METRICS:
        wide = df.pivot_table(index=["Cluster ID", "Prompt ID"],
                              columns="Name of Model", values=metric).dropna()
        if len(wide) < 5:
            continue
        if len(models) >= 3:
            try:
                stat, p = friedmanchisquare(*[wide[m] for m in models])
                rows.append({"metric": metric, "test": "Friedman", "comparison": "all models",
                             "n_pairs": len(wide), "statistic": stat, "p_value": p})
            except ValueError:
                pass
        for a, b in combinations(models, 2):
            diff = wide[b] - wide[a]
            if (diff == 0).all():
                p, stat = 1.0, 0.0
            else:
                stat, p = wilcoxon(wide[a], wide[b], zero_method="zsplit")
            rows.append({"metric": metric, "test": "Wilcoxon", "comparison": f"{b} vs {a}",
                         "n_pairs": len(wide), "mean_diff": diff.mean(),
                         "statistic": stat, "p_value": p})
    out = pd.DataFrame(rows)
    out["significant_p<0.05"] = out["p_value"] < 0.05
    out_path = path.replace("_with_cluster_id.csv", "_stats.csv")
    out.round(4).to_csv(out_path, index=False)
    print(out.round(4).to_string(index=False))
    print(f"\n-> {out_path}")
    print("Note: with only a few held-out clusters, p-values will be large; report them honestly.")


if __name__ == "__main__":
    main(sys.argv[1])
