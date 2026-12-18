"""Builds paste-ready LaTeX tables from the CSVs in 'Outputs round 2/' -> tables_round2.tex"""
import os, numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
O = os.path.join(ROOT, "Outputs round 2")
r = lambda f: pd.read_csv(os.path.join(O, f))

ABBR = {"Random": "RR", "Relevance-Only": "RO", "Revenue-Driven": "RD", "Static-Weighted-Sum": "WS",
        "Popularity-Based": "PB", "Content-Based": "CB", "IMOHAG (HASMO)": "IMOHAG",
        "TOPSIS (HASMO weights)": "TOPSIS-H", "TOPSIS (equal weights)": "TOPSIS-E"}
ORDER = ["Random", "Relevance-Only", "Revenue-Driven", "Static-Weighted-Sum", "Popularity-Based", "Content-Based",
         "TOPSIS (equal weights)", "TOPSIS (HASMO weights)", "IMOHAG (HASMO)"]
out = []

# ---------------- Table 6
s = r("table6_summary_round2.csv").set_index("Method")
rows = []
for m in ORDER:
    x = s.loc[m]
    rows.append(f"{ABBR[m]} & ${x['Precision@5_mean']:.3f}\\pm{x['Precision@5_std']:.3f}$ & ${x['nDCG@5_mean']:.3f}\\pm{x['nDCG@5_std']:.3f}$ "
                f"& ${x['Mean_Satisfaction_mean']:.3f}\\pm{x['Mean_Satisfaction_std']:.3f}$ & ${x['Mean_Revenue_mean']:.1f}\\pm{x['Mean_Revenue_std']:.1f}$ \\\\")
out.append(r"""% ===================== TABLE 6 (replace the existing table) =====================
\begin{table}[t]
\centering
\caption{Performance comparison of recommendation methods (mean $\pm$ std over 30 independent simulation runs, seeds 0--29). RR: Random; RO: Relevance-Only; RD: Revenue-Driven; WS: Static Weighted-Sum (equal weights 0.25, including the cost term); PB: Popularity-Based; CB: Content-Based; TOPSIS-E/-H: TOPSIS on the same four criteria with equal weights / with IMOHAG's weights. Revenue is the mean price of the recommended items (a simulation-internal proxy).}
\label{tab:main}
\footnotesize
\begin{tabular}{@{}lcccc@{}}
\toprule
Method & Precision@5 & nDCG@5 & Satisfaction & Revenue (USD) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ---------------- Table 7
w = r("table7_wilcoxon_round2.csv").set_index("Comparison")
def cell(row, m):
    sig = row[f"{m}_sig"]; sig = {"***": r"{*}{*}{*}", "**": r"{*}{*}", "*": r"{*}", "n.s.": "n.s."}[sig]
    rv = row[f"{m}_r"]; rv = f"{rv:.3f}" if abs(abs(rv) - 1) > 1e-9 and abs(rv) > 0.99 else f"{rv:.2f}"
    return f"{sig} $r={rv}$".replace("$r=-", "$r=-")
rows = []
for m in ORDER[:-1]:
    x = w.loc[f"IMOHAG vs {m}"]
    rows.append(f"IMOHAG vs {ABBR[m]} & " + " & ".join(cell(x, k) for k in ["Precision@5", "MAP", "nDCG@5", "Mean_Satisfaction", "Mean_Revenue"]) + r" \\")
out.append(r"""% ===================== TABLE 7 (replace the existing table; NEW: Revenue column, TOPSIS rows) =====================
\begin{table*}[t]
\centering
\caption{Paired Wilcoxon signed-rank significance and matched-pairs rank-biserial effect size ($r$; positive = IMOHAG higher) of IMOHAG vs.\ each baseline (matched by run, $N=30$). *** $p<0.001$, ** $p<0.01$, * $p<0.05$, n.s.\ = not significant. For revenue, $r=-1.00$ against RD and negative values against TOPSIS mean that the baseline attains higher revenue.}
\label{tab:wilcoxon}
\footnotesize
\begin{tabular}{@{}lccccc@{}}
\toprule
Comparison & Precision@5 & MAP & nDCG@5 & Satisfaction & Revenue \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
""")

# ---------------- Table: weight configurations
c = r("table_weight_configs.csv"); d = r("table_weight_random_draws_summary.csv").set_index("Unnamed: 0")["value"]
rows = [f"{x.Configuration.replace('1000-1029', '1000--1029')} & ({x.w_rel:.2f}, {x.w_sat:.2f}, {x.w_rev:.2f}, {x.w_cost:.2f}) & {x['Precision@5']:.3f} & {x.Satisfaction:.3f} & {x.Revenue:.1f} \\\\" for _, x in c.iterrows()]
out.append(r"""% ===================== NEW TABLE: weight configurations (Reviewer #5, point 4) =====================
\begin{table*}[t]
\centering
\caption{Performance on the 30 evaluation seeds (0--29) for weight configurations $(\lambda_1,\lambda_2,\lambda_3,\lambda_4)$ that were chosen independently of those seeds, plus two reference rows. The Precision@5 floor of the tuning criterion is 0.573 on these seeds (95\% of the Relevance-Only value, 0.603). The last block summarises 250 random draws from the weight simplex.}
\label{tab:weights}
\footnotesize
\begin{tabular}{@{}llccc@{}}
\toprule
Configuration & $(\lambda_1,\lambda_2,\lambda_3,\lambda_4)$ & Precision@5 & Satisfaction & Revenue (USD) \\
\midrule
""" + "\n".join(rows) + r"""
\midrule
\multicolumn{2}{@{}l}{250 random simplex draws: median [IQR]} & """
  + f"{d['P5_median']:.3f} [{d['P5_q25']:.3f}, {d['P5_q75']:.3f}] & {d['Sat_median']:.3f} [{d['Sat_q25']:.3f}, {d['Sat_q75']:.3f}] & {d['Rev_median']:.1f} [{d['Rev_q25']:.1f}, {d['Rev_q75']:.1f}]" + r""" \\
\multicolumn{2}{@{}l}{Percentile of the default among the draws} & """
  + f"{d['default_pctile_P5']:.0f} & {d['default_pctile_Sat']:.0f} & {d['default_pctile_Rev']:.0f}" + r""" \\
\bottomrule
\end{tabular}
\end{table*}
""")

# ---------------- Table: scenarios
p = r("table_scenarios_paired.csv"); m_ = r("table_scenarios_means.csv")
im = m_[m_.Method == "IMOHAG (HASMO)"].set_index("Scenario")
def pv(x): return "$<$0.001" if x < 0.001 else f"{x:.3f}"
rows = []
for _, x in p.iterrows():
    sc = x.Scenario.replace("%", r"\%").replace("=", "=").replace("rho", r"$\rho$").replace("sigma", r"$\sigma$").replace("delta", r"$\delta$").replace("m=60, n=20", "$m=60$, $n=20$").replace("m=240, n=80", "$m=240$, $n=80$")
    rows.append(f"{sc} & {im.loc[x.Scenario,'Precision@5']:.3f} & {im.loc[x.Scenario,'Mean_Satisfaction']:.3f} & {im.loc[x.Scenario,'Mean_Revenue']:.1f} "
                f"& ${x.vsWS_Sat_diff:+.4f}$ ({pv(x.vsWS_Sat_p)}) & ${x.vsWS_Rev_diff:+.1f}$ ({pv(x.vsWS_Rev_p)}) & ${x.vsWS_P5_diff:+.4f}$ ({pv(x.vsWS_P5_p)}) "
                f"& {'yes' if x.IMOHAG_highest_satisfaction else 'no'} \\\\")
out.append(r"""% ===================== NEW TABLE: robustness (Reviewer #5, point 3) =====================
\begin{table*}[t]
\centering
\caption{Robustness of the comparison to simulator assumptions (30 seeds per scenario, frozen default weights; one factor varied at a time except the combined closure and site-difficulty row). Left: IMOHAG means. Right: mean paired difference IMOHAG minus Static Weighted-Sum with the Wilcoxon $p$-value in parentheses. ``Highest satisfaction'': IMOHAG has the highest mean satisfaction among Random, RO, RD, WS, PB and both TOPSIS variants (CB was not re-evaluated in the sweep).}
\label{tab:robust}
\scriptsize
\begin{tabular}{@{}lccccccc@{}}
\toprule
Scenario & P@5 & Sat. & Rev. & $\Delta$Sat (p) & $\Delta$Rev (p) & $\Delta$P@5 (p) & Highest sat. \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
""")

# ---------------- Table: ablation
a = r("table_ablation_summary_N30.csv").set_index("Configuration")
rows = [f"{k} & {a.loc[k,'Mean_Relevance']:.3f} & {a.loc[k,'Mean_Satisfaction']:.3f} & {a.loc[k,'Mean_Revenue']:.1f} & {a.loc[k,'Mean_Cost']:.1f} \\\\"
        for k in ["Full HASMO", "No Relevance term", "No Satisfaction term", "No Revenue term", "No Cost term"]]
out.append(r"""% ===================== OPTIONAL TABLE: ablation numbers (N = 30) =====================
\begin{table}[t]
\centering
\caption{Ablation (mean over 30 runs, seeds 0--29): each term of Eq.~(6) set to zero in turn, remaining weights renormalised proportionally.}
\label{tab:ablation}
\footnotesize
\begin{tabular}{@{}lcccc@{}}
\toprule
Configuration & Relevance & Satisfaction & Revenue & Cost \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
open(os.path.join(O, "tables_round2.tex"), "w").write("\n".join(out))
print("written tables_round2.tex", sum(len(x) for x in out), "chars")
