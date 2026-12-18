"""
round2_utils.py
===============
Fast, vectorised re-implementation of the repository's evaluation path, used ONLY for the
Round-2 experiments that need many evaluations (weight grid search, scenario sweeps).

It replicates, exactly:
  * hasmo_score()              (src/hasmo.py)  -- min-max normalisation of revenue and cost
  * greedy_topk_selection()    (src/hasmo.py)  -- Algorithm 1: budget on PRICE, time on visit hours
  * Precision@5 / nDCG@5       (src/evaluate.py) -- computed on the UNCONSTRAINED ranking
  * mean satisfaction / revenue (src/stats_validation.py) -- pooled over the constrained selection

Equality with the slow reference path is checked in scripts/run_round2_experiments.py
(`--validate`) before any result is reported.
"""
import numpy as np

K = 5
_DISC = 1.0 / np.log2(np.arange(2, K + 2))
_IDCG = np.cumsum(_DISC)


class Instance:
    """One simulated run in matrix form. Unavailable (closed) pairs are masked out."""

    def __init__(self, users, interactions, seed):
        self.seed = seed
        uid = {u: i for i, u in enumerate(users["User_ID"].values)}
        pid = {p: i for i, p in enumerate(sorted(interactions["POI_ID"].unique(), key=lambda x: int(x[1:])))}
        m, n = len(uid), len(pid)
        self.m, self.n = m, n
        ui = interactions["User_ID"].map(uid).values
        pi = interactions["POI_ID"].map(pid).values
        self.avail = np.zeros((m, n), bool)
        self.avail[ui, pi] = True
        self._row_order = np.lexsort((pi, ui))          # row order of `interactions` for flat arrays

        def mat(col, fill=0.0):
            a = np.full((m, n), fill)
            a[ui, pi] = interactions[col].values
            return a

        self.frel, self.fsat = mat("f_rel_hat"), mat("f_sat_hat")
        self.rev, self.cost = mat("revenue"), mat("cost")
        self.price, self.visit = mat("price"), mat("visit_time")
        self.rel, self.tsat = mat("True_Relevance"), mat("true_satisfaction")
        self.pop = mat("popularity")
        self.budget = users["Budget_USD"].values.astype(float)
        self.tleft = users["Time_Budget_Days"].values.astype(float) * 8.0
        self.n_rows = int(self.avail.sum())
        # global min-max normalisation over the rows that exist (as in hasmo_score)
        self.rev_n = self._mm(self.rev)
        self.cost_n = self._mm(self.cost)

    def _mm(self, a):
        v = a[self.avail]
        lo, hi = v.min(), v.max()
        return np.where(self.avail, (a - lo) / (hi - lo) if hi - lo > 1e-9 else 0.0, 0.0)

    # ---------------------------------------------------------------- scores
    def hasmo(self, w):
        w = np.asarray(w, float)
        return w[0] * self.frel + w[1] * self.fsat + w[2] * self.rev_n - w[3] * self.cost_n

    def random(self):
        s = np.zeros((self.m, self.n))
        s[self.avail] = np.random.default_rng(self.seed).random(self.n_rows)   # row order = user-major
        return s

    def topsis(self, w):
        w = np.asarray(w, float)
        X = np.stack([self.frel, self.fsat, self.rev, self.cost], axis=-1)      # (m, n, 4)
        A = self.avail[..., None]
        norm = np.sqrt(np.where(A, X ** 2, 0.0).sum(axis=1, keepdims=True))
        norm[norm == 0] = 1e-9
        V = X / norm * w
        big = 1e18
        vmax = np.where(A, V, -big).max(axis=1, keepdims=True)
        vmin = np.where(A, V, big).min(axis=1, keepdims=True)
        best = np.concatenate([vmax[..., :3], vmin[..., 3:]], axis=-1)
        worst = np.concatenate([vmin[..., :3], vmax[..., 3:]], axis=-1)
        d_best = np.sqrt(((V - best) ** 2).sum(-1))
        d_worst = np.sqrt(((V - worst) ** 2).sum(-1))
        return d_worst / (d_best + d_worst + 1e-9)

    def methods(self, w_hasmo, include_topsis=True):
        wd = np.asarray(w_hasmo, float)
        out = {"Random": self.random(), "Relevance-Only": self.frel, "Revenue-Driven": self.rev_n,
               "Static-Weighted-Sum": self.hasmo([.25, .25, .25, .25]), "Popularity-Based": self.pop,
               "IMOHAG (HASMO)": self.hasmo(wd)}
        if include_topsis:
            out["TOPSIS (HASMO weights)"] = self.topsis(wd)
            out["TOPSIS (equal weights)"] = self.topsis([.25] * 4)
        return out

    # ---------------------------------------------------------------- metrics
    def evaluate(self, score, need_ndcg=True):
        S = np.where(self.avail, score, -np.inf)
        order = np.argsort(-S, axis=1, kind="stable")
        top = order[:, :K]
        R = np.take_along_axis(self.rel, top, axis=1)
        out = {"Precision@5": float(R.sum(1).mean() / K)}
        if need_ndcg:
            tot = (self.rel * self.avail).sum(1).astype(int)
            idcg = np.where(tot > 0, _IDCG[np.clip(tot, 1, K) - 1], np.inf)
            out["nDCG@5"] = float(((R @ _DISC) / idcg).mean())
        # constrained greedy selection (Algorithm 1), pooled over users
        sat_sum = rev_sum = cnt = 0
        price, visit, tsat, rev, avail = self.price, self.visit, self.tsat, self.rev, self.avail
        for u in range(self.m):
            b, t, n_sel = self.budget[u], self.tleft[u], 0
            for i in order[u]:
                if n_sel >= K:
                    break
                if not avail[u, i]:
                    continue
                if price[u, i] <= b and visit[u, i] <= t:
                    b -= price[u, i]; t -= visit[u, i]; n_sel += 1
                    sat_sum += tsat[u, i]; rev_sum += rev[u, i]; cnt += 1
        out["Mean_Satisfaction"] = sat_sum / cnt if cnt else np.nan
        out["Mean_Revenue"] = rev_sum / cnt if cnt else np.nan
        return out


def rank_biserial(a, b):
    """Matched-pairs rank-biserial r (same convention as Table 7): (R+ - R-) / (R+ + R-)."""
    from scipy import stats
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[d != 0]
    if d.size == 0:
        return 0.0
    rk = stats.rankdata(np.abs(d))
    return float((rk[d > 0].sum() - rk[d < 0].sum()) / rk.sum())


def paired_report(a, b, n_boot=10000, seed=0):
    """Paired Wilcoxon (two-sided), mean paired difference with 95% bootstrap CI, rank-biserial r."""
    from scipy import stats
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    p = np.nan if np.allclose(a, b) else float(stats.wilcoxon(a, b).pvalue)
    boots = np.random.default_rng(seed).choice(d, (n_boot, d.size)).mean(axis=1)
    return {"mean_diff": float(d.mean()), "ci_lo": float(np.percentile(boots, 2.5)),
            "ci_hi": float(np.percentile(boots, 97.5)), "p": p, "r": rank_biserial(a, b),
            "n_ab": int((d > 0).sum()), "n_ba": int((d < 0).sum())}


def stars(p):
    if np.isnan(p): return ""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."
