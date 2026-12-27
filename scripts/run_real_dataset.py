"""Reproduce the real-dataset evaluation in the section on applications, Table 14.

The Delic et al. (2018) ratings file is not redistributed here (no licence file
is published with it). This script downloads it on first run, or uses a local
copy pointed to by --csv / REALDATA_CSV.

Reproducible seeds (documented):
  users  : generate_users(282, 42)
  items  : generate_pois(10, 940830)
  noise  : numpy default_rng(942), std 0.12 on the satisfaction estimate
  weights: IMOHAG/TOPSIS (HASMO) = [0.35, 0.35, 0.20, 0.10];
           Static Weighted-Sum / TOPSIS (equal) = [0.25, 0.25, 0.25, 0.25]

Writes:
  sim_table_real_dataset.csv
"""

"""Reproduce the real-dataset evaluation (Section 6.8 and Table 14).

The Delic et al. (2018) ratings file is not redistributed here (no licence file
is published with it). This script downloads it on first run, or uses a local
copy pointed to by --csv / REALDATA_CSV.

Reproducible seeds (documented):
  users  : generate_users(282, 42)
  items  : generate_pois(10, 940830)
  noise  : numpy default_rng(942), std 0.12 on the satisfaction estimate
  weights: IMOHAG/TOPSIS (HASMO) = [0.35, 0.35, 0.20, 0.10];
           Static Weighted-Sum / TOPSIS (equal) = [0.25, 0.25, 0.25, 0.25]

Writes:
  sim_table_real_dataset.csv
"""

import argparse
import os
import sys
import urllib.request

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.data_generation import generate_users, generate_pois
from src.sim_utils import Instance, paired_report

RATINGS_URL = (
    "https://raw.githubusercontent.com/amradelic/Group-decision-making-dataset/"
    "main/ratings.csv"
)
OUT = os.path.join(ROOT, "Outputs")


def get_ratings_path(cli_path=None):
    if cli_path and os.path.exists(cli_path):
        return cli_path
    env = os.environ.get("REALDATA_CSV")
    if env and os.path.exists(env):
        return env
    cache = os.path.join(ROOT, "data", "real", "ratings.csv")
    if os.path.exists(cache):
        return cache
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    print("Downloading ratings.csv from", RATINGS_URL)
    urllib.request.urlretrieve(RATINGS_URL, cache)
    return cache


def build_instance(csv_path):
    ratings = pd.read_csv(csv_path)
    users_sorted = sorted(ratings["user"].unique())
    items_sorted = sorted(ratings["item"].unique(), key=lambda x: int(x[1:]))
    piv = ratings.pivot(index="user", columns="item", values="rating").reindex(
        index=users_sorted, columns=items_sorted
    )
    vals = piv.values
    avail = ~np.isnan(vals)

    gu = generate_users(282, 42)
    gu_ids = list(gu["User_ID"].values)
    gp = generate_pois(10, 940830)
    rng = np.random.default_rng(942)

    rows = []
    for ui in range(len(users_sorted)):
        for pi in range(len(items_sorted)):
            if not avail[ui, pi]:
                continue
            r = vals[ui, pi]
            rows.append(
                {
                    "User_ID": gu_ids[ui],
                    "POI_ID": items_sorted[pi],
                    "f_rel_hat": 1.0 if r >= 6 else 0.0,
                    "f_sat_hat": float(
                        np.clip(r / 10.0 + rng.normal(0.0, 0.12), 0.0, 1.0)
                    ),
                    "revenue": float(gp["Price_USD"].values[pi]),
                    "cost": float(
                        gp["Price_USD"].values[pi]
                        + gp["Visit_Time_Hours"].values[pi] * 8.0
                    ),
                    "price": float(gp["Price_USD"].values[pi]),
                    "visit_time": float(gp["Visit_Time_Hours"].values[pi]),
                    "True_Relevance": 1.0 if r >= 6 else 0.0,
                    "true_satisfaction": float(r / 10.0),
                    "true_relevance_prob": float(r / 10.0),
                    "popularity": float(gp["Popularity"].values[pi]),
                }
            )
    inter = pd.DataFrame(rows)
    inst = Instance(gu, inter, 42)
    return inst, vals, avail


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=None, help="path to ratings.csv")
    args = parser.parse_args()

    os.makedirs(OUT, exist_ok=True)
    csv_path = get_ratings_path(args.csv)
    inst, vals, avail = build_instance(csv_path)

    W_H = [0.35, 0.35, 0.20, 0.10]
    res = inst.methods(W_H)

    names = [
        "Random",
        "Relevance-Only",
        "Revenue-Driven",
        "Static-Weighted-Sum",
        "Popularity-Based",
        "IMOHAG (HASMO)",
        "TOPSIS (HASMO weights)",
        "TOPSIS (equal weights)",
    ]
    rows = []
    scores = {}
    for name in names:
        if name == "Random":
            sc = inst.random()
        elif name == "Relevance-Only":
            sc = np.where(inst.avail, inst.rel, -np.inf)
        elif name == "Revenue-Driven":
            sc = inst.rev_n
        elif name == "Static-Weighted-Sum":
            sc = res["Static-Weighted-Sum"]
        elif name == "Popularity-Based":
            sc = inst.pop
        elif name == "IMOHAG (HASMO)":
            sc = res["IMOHAG (HASMO)"]
        elif name == "TOPSIS (HASMO weights)":
            sc = res["TOPSIS (HASMO weights)"]
        else:
            sc = res["TOPSIS (equal weights)"]
        scores[name] = sc
        m = inst.evaluate(sc)
        rows.append(
            {
                "Method": name,
                "Precision@5": m["Precision@5"],
                "nDCG@5": m["nDCG@5"],
                "Mean_Satisfaction": m["Mean_Satisfaction"],
                "Mean_Revenue": m["Mean_Revenue"],
            }
        )
    df = pd.DataFrame(rows)
    csv_out = os.path.join(OUT, "sim_table_real_dataset.csv")
    df.to_csv(csv_out, index=False)
    print(df.round(4).to_string(index=False))
    print("saved", csv_out)

    # paired per-user tests: IMOHAG vs Static Weighted-Sum
    def peruser(score):
        S = np.where(inst.avail, score, -np.inf)
        order = np.argsort(-S, axis=1, kind="stable")
        sat, rev = [], []
        for u in range(inst.m):
            b, t, n = inst.budget[u], inst.tleft[u], 0
            s = r = 0.0
            for i in order[u]:
                if n >= 5:
                    break
                if not inst.avail[u, i]:
                    continue
                if inst.price[u, i] <= b and inst.visit[u, i] <= t:
                    b -= inst.price[u, i]
                    t -= inst.visit[u, i]
                    n += 1
                    s += inst.tsat[u, i]
                    r += inst.rev[u, i]
            sat.append(s / n if n else float("nan"))
            rev.append(r / n if n else float("nan"))
        return np.asarray(sat), np.asarray(rev)

    sat_im, rev_im = peruser(scores["IMOHAG (HASMO)"])
    sat_ws, rev_ws = peruser(scores["Static-Weighted-Sum"])
    pr_sat = paired_report(sat_im, sat_ws)
    pr_rev = paired_report(rev_im, rev_ws)
    print("\nPaired IMOHAG vs Static Weighted-Sum:")
    print(
        "  satisfaction: mean diff = %.4f, r = %.3f, p = %.3g"
        % (pr_sat["mean_diff"], pr_sat["r"], pr_sat["p"])
    )
    print(
        "  revenue     : mean diff = %.2f, r = %.3f, p = %.3g"
        % (pr_rev["mean_diff"], pr_rev["r"], pr_rev["p"])
    )


if __name__ == "__main__":
    main()
