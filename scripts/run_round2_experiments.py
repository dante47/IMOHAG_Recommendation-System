"""
run_round2_experiments.py
=========================
Round-2 experiments for IMOHAG (ESWA-D-26-01864, Reviewers #4 and #5).

Run from the repository root:   python scripts/run_round2_experiments.py --stage <name>

Stages (each caches its result in "Outputs round 2/"):
  validate    fast evaluator == repository reference path (must print max diff ~ 0)
  tune_eval   weight grid on the EVALUATION seeds 0-29   (diagnostic only: shows what the
              Section 5.2.1 criterion selects if it were run on the reporting data)
  tune_tune   weight grid on the disjoint TUNING seeds 1000-1029 (the valid protocol)
  main        Tables 6-7 with TOPSIS added and a Revenue column (reference path, seeds 0-29)
  configs     performance for independently chosen weight configurations (evaluation seeds)
  scenarios   robustness of the frozen default weights to simulator assumptions
  ablation    ablation study with N = 30 runs
  all         everything above, in order

Seeds: EVAL = 0..29 (Tables 6-7), TUNE = 1000..1029 (never used for any reported number).
"""
import argparse, itertools, os, sys, time
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.data_generation import generate_simulation_instance as gen
from src.baselines import all_methods
from src.hasmo import DEFAULT_WEIGHTS
from src.stats_validation import (run_multi_seed_evaluation, summarize_with_ci, ablation_study)
from src.round2_utils import Instance, paired_report, stars

OUT = os.path.join(ROOT, "Outputs round 2")
os.makedirs(OUT, exist_ok=True)
EVAL_SEEDS, TUNE_SEEDS = list(range(0, 30)), list(range(1000, 1030))
W_DEF = np.array([DEFAULT_WEIGHTS[k] for k in ("rel", "sat", "rev", "cost")])
P5_FLOOR_FRACTION = 0.95            # "Precision@5 within 5% of the relevance-only maximum" (Sec. 5.2.1)
METRICS = ["Precision@5", "MAP", "nDCG@5", "Mean_Satisfaction", "Mean_Revenue"]


def path(name): return os.path.join(OUT, name)
def instances(seeds, **kw): return [Instance(*(lambda t: (t[0], t[2]))(gen(120, 40, s, **kw)), s) for s in seeds]


def simplex_grid(step):
    n = int(round(1 / step))
    for a in itertools.product(range(n + 1), repeat=3):
        if sum(a) <= n:
            yield np.array(list(a) + [n - sum(a)]) * step


# ------------------------------------------------------------------ stages
def stage_validate():
    from src.stats_validation import _method_metrics_for_run
    worst = 0.0
    for kw in [dict(), dict(closure_prob=0.15), dict(opp_cost=16.0)]:
        for seed in (0, 3):
            u, p, i = gen(120, 40, seed, **kw)
            slow = _method_metrics_for_run(u, i, all_methods(i, u, seed=seed, include_topsis=True)).set_index("Method")
            inst = Instance(u, i, seed)
            for name, sc in inst.methods(W_DEF).items():
                f = inst.evaluate(sc)
                for k in ("Precision@5", "nDCG@5", "Mean_Satisfaction", "Mean_Revenue"):
                    worst = max(worst, abs(f[k] - slow.loc[name, k]))
    print(f"max |fast - reference| = {worst:.2e}")


def grid(seeds, step=0.05):
    insts = instances(seeds)
    ro = np.mean([x.evaluate(x.frel, need_ndcg=False)["Precision@5"] for x in insts])
    rows = []
    for w in simplex_grid(step):
        ev = [x.evaluate(x.hasmo(w), need_ndcg=False) for x in insts]
        rows.append((*w, np.mean([e["Precision@5"] for e in ev]), np.mean([e["Mean_Satisfaction"] for e in ev]),
                     np.mean([e["Mean_Revenue"] for e in ev])))
    df = pd.DataFrame(rows, columns=["w_rel", "w_sat", "w_rev", "w_cost", "P5", "Sat", "Rev"])
    df.attrs["ro_p5"] = ro
    df["feasible"] = df.P5 >= P5_FLOOR_FRACTION * ro
    return df, ro


def stage_tune(which):
    seeds = EVAL_SEEDS if which == "eval" else TUNE_SEEDS
    t = time.time()
    df, ro = grid(seeds)
    df.to_csv(path(f"grid_{which}_seeds.csv"), index=False)
    f = df[df.feasible].sort_values("Sat", ascending=False)
    print(f"[{which}] RO P@5 = {ro:.4f}, floor = {P5_FLOOR_FRACTION*ro:.4f}, feasible {int(df.feasible.sum())}/{len(df)} ({time.time()-t:.0f}s)")
    print(f.head(8).round(4).to_string(index=False))


def stage_main():
    t = time.time()
    df = run_multi_seed_evaluation(n_runs=30, include_topsis=True)
    df.to_csv(path("table_all_runs_raw_round2.csv"), index=False)
    s = summarize_with_ci(df, METRICS)
    s.to_csv(path("table6_summary_round2.csv"), index=False)
    ref = "IMOHAG (HASMO)"
    rows = []
    for other in [m for m in df.Method.unique() if m != ref]:
        row = {"Comparison": f"IMOHAG vs {other}"}
        for m in METRICS:
            a = df[df.Method == ref].sort_values("Run")[m].values
            b = df[df.Method == other].sort_values("Run")[m].values
            r = paired_report(a, b)
            row.update({f"{m}_p": r["p"], f"{m}_sig": stars(r["p"]), f"{m}_r": r["r"],
                        f"{m}_mean_diff": r["mean_diff"], f"{m}_ci_lo": r["ci_lo"], f"{m}_ci_hi": r["ci_hi"]})
        rows.append(row)
    pd.DataFrame(rows).to_csv(path("table7_wilcoxon_round2.csv"), index=False)
    print(s[["Method"] + [f"{m}_mean" for m in METRICS]].round(4).to_string(index=False))
    print(f"({time.time()-t:.0f}s)")


def best_weights(csv):
    df = pd.read_csv(path(csv))
    return df[df.feasible].sort_values("Sat", ascending=False).iloc[0][["w_rel", "w_sat", "w_rev", "w_cost"]].values.astype(float)


def stage_configs():
    insts = instances(EVAL_SEEDS)
    w_tuned = best_weights("grid_tune_seeds.csv")
    w_evalopt = best_weights("grid_eval_seeds.csv")

    def run(w):
        ev = [x.evaluate(x.hasmo(w), need_ndcg=False) for x in insts]
        return (np.mean([e["Precision@5"] for e in ev]), np.mean([e["Mean_Satisfaction"] for e in ev]),
                np.mean([e["Mean_Revenue"] for e in ev]))

    named = {
        "Equal weights (= Static Weighted-Sum)": [.25, .25, .25, .25],
        "Default (published)": list(W_DEF),
        "Tuned on tuning seeds 1000-1029": list(w_tuned),
        "Evaluation-seed optimum (post hoc, upper bound only)": list(w_evalopt),
        "Relevance-heavy": [.6, .2, .1, .1], "Satisfaction-heavy": [.2, .6, .1, .1],
        "Revenue-heavy": [.2, .2, .5, .1], "Cost-heavy": [.2, .2, .1, .5],
    }
    rows = []
    for name, w in named.items():
        p5, sat, rev = run(w)
        rows.append({"Configuration": name, "w_rel": w[0], "w_sat": w[1], "w_rev": w[2], "w_cost": w[3],
                     "Precision@5": p5, "Satisfaction": sat, "Revenue": rev})
    pd.DataFrame(rows).to_csv(path("table_weight_configs.csv"), index=False)

    rng = np.random.default_rng(123)
    draws = rng.dirichlet([1, 1, 1, 1], size=250)
    res = np.array([run(w) for w in draws])
    ro = np.mean([x.evaluate(x.frel, need_ndcg=False)["Precision@5"] for x in insts])
    d5, dsat, drev = run(W_DEF)
    feas = res[:, 0] >= P5_FLOOR_FRACTION * ro
    summ = {"n_draws": 250, "RO_P5": ro, "share_feasible_P5_floor": feas.mean(),
            "P5_median": np.median(res[:, 0]), "P5_q25": np.percentile(res[:, 0], 25), "P5_q75": np.percentile(res[:, 0], 75),
            "Sat_median": np.median(res[:, 1]), "Sat_q25": np.percentile(res[:, 1], 25), "Sat_q75": np.percentile(res[:, 1], 75),
            "Rev_median": np.median(res[:, 2]), "Rev_q25": np.percentile(res[:, 2], 25), "Rev_q75": np.percentile(res[:, 2], 75),
            "default_pctile_P5": (res[:, 0] < d5).mean() * 100, "default_pctile_Sat": (res[:, 1] < dsat).mean() * 100,
            "default_pctile_Rev": (res[:, 2] < drev).mean() * 100,
            "share_draws_with_Sat_above_default_and_feasible": ((res[:, 1] > dsat) & feas).mean()}
    pd.Series(summ).to_csv(path("table_weight_random_draws_summary.csv"), header=["value"])
    print(pd.DataFrame(rows).round(4).to_string(index=False)); print(pd.Series(summ).round(4).to_string())


SCENARIOS = {
    "Baseline (manuscript)": dict(),
    "Opportunity cost 0 USD/h": dict(opp_cost=0.0), "Opportunity cost 4 USD/h": dict(opp_cost=4.0),
    "Opportunity cost 12 USD/h": dict(opp_cost=12.0), "Opportunity cost 16 USD/h": dict(opp_cost=16.0),
    "Budget-preference rho = 0.3": dict(pref_budget_rho=0.3), "Budget-preference rho = 0.6": dict(pref_budget_rho=0.6),
    "Seasonal closure 10%": dict(closure_prob=0.10), "Seasonal closure 25%": dict(closure_prob=0.25),
    "Closure 10% + site difficulty (delta=0.5)": dict(closure_prob=0.10, difficulty_delta=0.5),
    "Estimation noise sigma = 0.05": dict(est_noise=0.05), "Estimation noise sigma = 0.25": dict(est_noise=0.25),
    "Estimation noise sigma = 0.40": dict(est_noise=0.40),
    "Size m=60, n=20": dict(size=(60, 20)), "Size m=240, n=80": dict(size=(240, 80)),
}


def stage_scenarios(only=None, tag=""):
    out_rows, paired_rows = [], []
    for name, kw in SCENARIOS.items():
        if only and name not in only: continue
        kw = dict(kw); m, n = kw.pop("size", (120, 40))
        per = {}
        for s in EVAL_SEEDS:
            u, p, i = gen(m, n, s, **kw)
            inst = Instance(u, i, s)
            for meth, sc in inst.methods(W_DEF).items():
                per.setdefault(meth, []).append(inst.evaluate(sc))
        means = {meth: {k: np.mean([r[k] for r in v]) for k in v[0]} for meth, v in per.items()}
        for meth, d in means.items():
            out_rows.append({"Scenario": name, "Method": meth, **d})
        row = {"Scenario": name}
        for ref_name, ref_key in (("WS", "Static-Weighted-Sum"), ("TOPSIS", "TOPSIS (HASMO weights)")):
            for k, lab in (("Precision@5", "P5"), ("Mean_Satisfaction", "Sat"), ("Mean_Revenue", "Rev")):
                r = paired_report([x[k] for x in per["IMOHAG (HASMO)"]], [x[k] for x in per[ref_key]], n_boot=2000)
                row.update({f"vs{ref_name}_{lab}_diff": r["mean_diff"], f"vs{ref_name}_{lab}_p": r["p"], f"vs{ref_name}_{lab}_r": r["r"]})
        sat = {meth: d["Mean_Satisfaction"] for meth, d in means.items()}
        row["IMOHAG_highest_satisfaction"] = max(sat, key=sat.get) == "IMOHAG (HASMO)"
        row["IMOHAG_P5_minus_RO"] = means["IMOHAG (HASMO)"]["Precision@5"] - means["Relevance-Only"]["Precision@5"]
        row["Rev_best_method"] = max(means, key=lambda x: means[x]["Mean_Revenue"])
        paired_rows.append(row)
        print(f"done: {name}", flush=True)
    suffix = tag
    pd.DataFrame(out_rows).to_csv(path(f"table_scenarios_means{suffix}.csv"), index=False)
    pd.DataFrame(paired_rows).to_csv(path(f"table_scenarios_paired{suffix}.csv"), index=False)


def stage_ablation():
    t = time.time()
    raw, summ = ablation_study(n_runs=30)
    raw.to_csv(path("table_ablation_raw_N30.csv"), index=False)
    summ.to_csv(path("table_ablation_summary_N30.csv"), index=False)
    print(summ.round(4).to_string(index=False)); print(f"({time.time()-t:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=["validate", "tune_eval", "tune_tune", "main", "configs", "scenarios", "ablation", "all"])
    a = ap.parse_args()
    seq = {"validate": stage_validate, "tune_eval": lambda: stage_tune("eval"), "tune_tune": lambda: stage_tune("tune"),
           "main": stage_main, "configs": stage_configs, "scenarios": stage_scenarios, "ablation": stage_ablation}
    for k in (list(seq) if a.stage == "all" else [a.stage]):
        print(f"\n=== {k} ==="); seq[k]()
