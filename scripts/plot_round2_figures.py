"""Regenerates Figure 7 (ablation study) with N = 30 runs from Outputs round 2/table_ablation_summary_N30.csv."""
import os, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "Outputs round 2")
df = pd.read_csv(os.path.join(OUT, "table_ablation_summary_N30.csv"))
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
for ax, col in zip(axes, ["Mean_Relevance", "Mean_Satisfaction", "Mean_Revenue"]):
    d = df.sort_values(col, ascending=False)
    colors = ["#c0392b" if c == "Full HASMO" else "#5b6fcf" for c in d["Configuration"]]
    ax.bar(d["Configuration"], d[col], color=colors)
    ax.set_title(col)
    ax.set_xticks(range(len(d)))
    ax.set_xticklabels(d["Configuration"], rotation=30, ha="right")
fig.suptitle("Ablation study: contribution of each HASMO objective term (mean over 30 runs)")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig7_ablation_study_N30.png"), dpi=200)
print("saved fig7_ablation_study_N30.png")
