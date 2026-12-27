

import numpy as np
import pandas as pd
from .hasmo import hasmo_score, _normalize01


def random_score(interactions: pd.DataFrame, seed: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series(rng.random(len(interactions)), index=interactions.index)


def relevance_only_score(interactions: pd.DataFrame) -> pd.Series:
    return interactions["f_rel_hat"].copy()


def revenue_driven_score(interactions: pd.DataFrame) -> pd.Series:
    return pd.Series(_normalize01(interactions["revenue"].values), index=interactions.index)


def static_weighted_sum_score(interactions: pd.DataFrame) -> pd.Series:
    equal_w = {"rel": 0.25, "sat": 0.25, "rev": 0.25, "cost": 0.25}
    return hasmo_score(interactions, equal_w)


def popularity_based_score(interactions: pd.DataFrame) -> pd.Series:
    return interactions["popularity"].copy()


def content_based_score(interactions: pd.DataFrame, users: pd.DataFrame) -> pd.Series:
    pref_lookup = users.set_index("User_ID")[["Pref_Culture", "Pref_Adventure", "Pref_Relax"]]
    cat_to_onehot = {
        "Culture": np.array([1, 0, 0]),
        "Adventure": np.array([0, 1, 0]),
        "Relax": np.array([0, 0, 1]),
    }
    scores = np.zeros(len(interactions))
    for pos, (_, row) in enumerate(interactions.iterrows()):
        u_vec = pref_lookup.loc[row["User_ID"]].values.astype(float)
        p_vec = cat_to_onehot[row["Category"]].astype(float)
        denom = (np.linalg.norm(u_vec) * np.linalg.norm(p_vec)) + 1e-9
        scores[pos] = float(np.dot(u_vec, p_vec) / denom)
    return pd.Series(scores, index=interactions.index)


def topsis_score(interactions: pd.DataFrame, weights=(0.25, 0.25, 0.25, 0.25)) -> pd.Series:
    scores = np.zeros(len(interactions))
    for user_id, group in interactions.groupby("User_ID"):
        idx = group.index
        M = group[["f_rel_hat", "f_sat_hat", "revenue", "cost"]].values.astype(float)
        norm = np.sqrt((M ** 2).sum(axis=0))
        norm[norm == 0] = 1e-9
        M_norm = M / norm
        M_w = M_norm * w
        ideal_best = np.array([M_w[:, 0].max(), M_w[:, 1].max(), M_w[:, 2].max(), M_w[:, 3].min()])
        ideal_worst = np.array([M_w[:, 0].min(), M_w[:, 1].min(), M_w[:, 2].min(), M_w[:, 3].max()])
        d_best = np.sqrt(((M_w - ideal_best) ** 2).sum(axis=1))
        d_worst = np.sqrt(((M_w - ideal_worst) ** 2).sum(axis=1))
        closeness = d_worst / (d_best + d_worst + 1e-9)
        scores[interactions.index.get_indexer(idx)] = closeness
    return pd.Series(scores, index=interactions.index)


def all_methods(interactions: pd.DataFrame, users: pd.DataFrame, seed: int = 0,
                include_topsis: bool = False, imohag_weights: dict = None) -> dict:
   
    methods = {
        "Random": random_score(interactions, seed=seed),
        "Relevance-Only": relevance_only_score(interactions),
        "Revenue-Driven": revenue_driven_score(interactions),
        "Static-Weighted-Sum": static_weighted_sum_score(interactions),
        "Popularity-Based": popularity_based_score(interactions),
        "Content-Based": content_based_score(interactions, users),
        "IMOHAG (HASMO)": hasmo_score(interactions, imohag_weights),
    }
    if include_topsis:
     
        from .hasmo import DEFAULT_WEIGHTS as _W
        methods["TOPSIS (HASMO weights)"] = topsis_score(interactions, (_W["rel"], _W["sat"], _W["rev"], _W["cost"]))
        methods["TOPSIS (equal weights)"] = topsis_score(interactions)
    return methods
