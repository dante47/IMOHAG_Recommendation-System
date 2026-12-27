"""Reproduce Figure 3(a): 30-seed weight-sensitivity sweep.

For each lambda_sat in {0.0, 0.1, ..., 1.0}, the remaining weight budget is split
equally across relevance, revenue and cost. Mean true relevance, mean true
satisfaction and mean revenue of the selected items are averaged over the 30
evaluation seeds (0-29), using the same stable score ordering as Instance.evaluate.

Writes:
  Outputs after revision/table_weight_sensitivity_30seeds.csv
  Outputs after revision/fig3a_weight_sensitivity.png
"""
import os
import sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.data_generation import generate_simulation_instance as gen
from src.round2_utils import Instance, K

SEEDS = list(range(30))                 # evaluation seeds (0-29)
LAMBDAS = np.round(np.linspace(0.0, 1.0, 11), 1)
OUT = os.path.join(ROOT, "Outputs after revision")


def selection_metrics(inst, w):
    """Mean true relevance probability, satisfaction and revenue of selected items."""
    score = inst.hasmo(w)
    S = np.where(inst.avail, score, -np.inf)
    order = np.argsort(-S, axis=1, kind="stable")   # deterministic tie-breaking
    rel = sat = rev = 0.0
    cnt = 0
    for u in range(inst.m):
        b, t, n_sel = inst.budget[u], inst.tleft[u], 0
        for i in order[u]:
            if n_sel >= K:
                break
            if not inst.avail[u, i]:
                continue
            if inst.price[u, i] <= b and inst.visit[u, i] <= t:
                b -= inst.price[u, i]
                t -= inst.visit[u, i]
                n_sel += 1
                rel += inst.rprob[u, i]
                sat += inst.tsat[u, i]
                rev += inst.rev[u, i]
                cnt += 1
    return rel / cnt, sat / cnt, rev / cnt


def main():
    os.makedirs(OUT, exist_ok=True)
    insts = []
    for seed in SEEDS:
        users, pois, inter = gen(120, 40, seed)
        insts.append(Instance(users, inter, seed))

    rows = []
    for lam in LAMBDAS:
        remaining = 1.0 - lam
        w = [remaining / 3.0, lam, remaining / 3.0, remaining / 3.0]
        per = np.array([selection_metrics(inst, w) for inst in insts])
        rows.append({
            "lambda_sat": float(lam),
            "mean_true_relevance_prob": float(per[:, 0].mean()),
            "mean_true_satisfaction": float(per[:, 1].mean()),
            "mean_revenue": float(per[:, 2].mean()),
        })
    df = pd.DataFrame(rows)
    csv_path = os.path.join(OUT, "table_weight_sensitivity_30seeds.csv")
    df.to_csv(csv_path, index=False)
    print(df.round(4).to_string(index=False))
    print("saved", csv_path)

    # Figure 3(a): relevance and satisfaction on the left axis, revenue on the right axis
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = df["lambda_sat"].values
    fig, ax1 = plt.subplots(figsize=(6.3, 4.5))
    l1, = ax1.plot(x, df["mean_true_relevance_prob"], "o-", color="#1f77b4", ms=4, lw=1.3,
                   label="Mean true relevance")
    l2, = ax1.plot(x, df["mean_true_satisfaction"], "s-", color="#ff7f0e", ms=4, lw=1.3,
                   label="Mean true satisfaction")
    ax1.set_xlabel(r"Satisfaction weight ($\lambda_2$)")
    ax1.set_ylabel("Score of selected items (0\u20131)")
    ax1.set_xlim(-0.04, 1.04)
    ax1.set_ylim(0.53, 0.81)
    ax1.grid(True, alpha=0.3, linewidth=0.6)
    ax2 = ax1.twinx()
    l3, = ax2.plot(x, df["mean_revenue"], "^-", color="#2ca02c", ms=4.5, lw=1.3,
                   label="Mean revenue (USD)")
    ax2.set_ylabel("Mean revenue of selected items (USD)")
    ax2.set_ylim(83.3, 86.2)
    ax2.ticklabel_format(axis="y", useOffset=False)
    ax1.set_title("Weight sensitivity (mean over 30 seeds; remaining weight split equally)")
    ax1.legend(handles=[l1, l2, l3], loc="lower center", bbox_to_anchor=(0.5, -0.36),
               ncol=3, frameon=False)
    fig.tight_layout()
    png_path = os.path.join(OUT, "fig3a_weight_sensitivity.png")
    fig.savefig(png_path, dpi=200, bbox_inches="tight")
    print("saved", png_path)


if __name__ == "__main__":
    main()
