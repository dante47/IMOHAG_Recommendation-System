
import numpy as np
import pandas as pd

CATEGORIES = ["Culture", "Adventure", "Relax"]


def generate_users(n_users: int, seed: int, pref_budget_rho: float = 0.0) -> pd.DataFrame:
 
    rng = np.random.default_rng(seed)
    prefs = rng.dirichlet(alpha=[2, 2, 2], size=n_users)
    budget = rng.gamma(shape=9.0, scale=40.0, size=n_users)
    time_budget = np.clip(rng.normal(3.0, 0.7, size=n_users), 1.0, 6.0)
    perception_noise = rng.beta(2, 8, size=n_users)

    if pref_budget_rho:
   
        from scipy import stats as _st
        rr = np.random.default_rng(seed + 7)
        z_b = _st.norm.ppf(_st.rankdata(budget) / (n_users + 1))
        z = pref_budget_rho * z_b + np.sqrt(1.0 - pref_budget_rho ** 2) * rr.standard_normal(n_users)
        target_rank = np.argsort(np.argsort(z))          # rank of each user's target value
        prefs = prefs[np.argsort(prefs[:, 1])][target_rank]   # k-th smallest Adventure share -> rank-k user

    users = pd.DataFrame({
        "User_ID": [f"U{i+1}" for i in range(n_users)],
        "Pref_Culture": prefs[:, 0],
        "Pref_Adventure": prefs[:, 1],
        "Pref_Relax": prefs[:, 2],
        "Budget_USD": budget,
        "Time_Budget_Days": time_budget,
        "Perception_Noise_Scale": perception_noise,
    })
    return users


def generate_pois(n_pois: int, seed: int, difficulty_delta: float = 0.0) -> pd.DataFrame:

    rng = np.random.default_rng(seed + 1)
    category = rng.choice(CATEGORIES, size=n_pois)
    quality = rng.beta(2, 2, size=n_pois)
    price = rng.gamma(shape=3.0, scale=30.0, size=n_pois) + 10.0
    visit_time = rng.uniform(1.0, 6.0, size=n_pois)
    pop_raw = (rng.pareto(a=1.5, size=n_pois) + 1.0)
    popularity = (pop_raw - pop_raw.min()) / (pop_raw.max() - pop_raw.min() + 1e-9)
    if difficulty_delta:
        # Robustness scenario: site difficulty ~ Beta(2,2) lengthens the effective visit time by a
        # factor (1 + delta * difficulty). Drawn after all other draws so default streams are unchanged.
        difficulty = rng.beta(2, 2, size=n_pois)
        visit_time = visit_time * (1.0 + difficulty_delta * difficulty)

    pois = pd.DataFrame({
        "POI_ID": [f"P{i+1}" for i in range(n_pois)],
        "Category": category,
        "Quality": quality,
        "Price_USD": price,
        "Visit_Time_Hours": visit_time,
        "Popularity": popularity,
    })
    return pois


def _category_match(user_row, poi_row) -> float:
    pref_map = {
        "Culture": user_row["Pref_Culture"],
        "Adventure": user_row["Pref_Adventure"],
        "Relax": user_row["Pref_Relax"],
    }
    return pref_map[poi_row["Category"]]


def build_interaction_table(users: pd.DataFrame, pois: pd.DataFrame, seed: int,
                            est_noise: float = 0.12, opp_cost: float = 8.0,
                            closure_prob: float = 0.0) -> pd.DataFrame:
  
    rng_eval = np.random.default_rng(seed + 100)   # ground-truth stream
    rng_pred = np.random.default_rng(seed + 900)   # prediction/estimation-error stream

    rows = []
    for _, u in users.iterrows():
        for _, p in pois.iterrows():
            match = _category_match(u, p)
            true_rel_prob = np.clip(0.5 * match + 0.5 * p["Quality"], 0, 1)
            true_relevance = int(rng_eval.random() < true_rel_prob)

            sat_noise = rng_eval.normal(0, u["Perception_Noise_Scale"])
            true_satisfaction = float(np.clip(0.6 * true_rel_prob + 0.4 * p["Quality"] + sat_noise, 0, 1))

            # Recommender only ever sees these noisy estimates:
            est_noise_rel = rng_pred.normal(0, est_noise)
            f_rel_hat = float(np.clip(true_rel_prob + est_noise_rel, 0, 1))
            est_noise_sat = rng_pred.normal(0, est_noise)
            f_sat_hat = float(np.clip(true_satisfaction + est_noise_sat, 0, 1))

            revenue = float(p["Price_USD"])
            cost = float(p["Price_USD"] + p["Visit_Time_Hours"] * opp_cost)

            rows.append({
                "User_ID": u["User_ID"], "POI_ID": p["POI_ID"], "Category": p["Category"],
                "true_relevance_prob": true_rel_prob, "True_Relevance": true_relevance,
                "true_satisfaction": true_satisfaction,
                "f_rel_hat": f_rel_hat, "f_sat_hat": f_sat_hat,
                "revenue": revenue, "cost": cost,
                "popularity": p["Popularity"], "price": p["Price_USD"],
                "visit_time": p["Visit_Time_Hours"],
            })
    df = pd.DataFrame(rows)
    if closure_prob:
        # Robustness scenario: seasonal closure -- each (tourist, POI) pair is unavailable with
        # probability closure_prob. Separate RNG; rows are dropped so every method sees the same set.
        rng_closure = np.random.default_rng(seed + 500)
        keep = rng_closure.random(len(df)) >= closure_prob
        df = df.loc[keep].reset_index(drop=True)
    return df


def generate_simulation_instance(n_users: int, n_pois: int, seed: int,
                                 est_noise: float = 0.12, opp_cost: float = 8.0,
                                 closure_prob: float = 0.0, pref_budget_rho: float = 0.0,
                                 difficulty_delta: float = 0.0):
    """Convenience wrapper returning (users_df, pois_df, interactions_df) for one run/seed.
    All optional arguments default to the values used in the manuscript (no behavioural change)."""
    users = generate_users(n_users, seed, pref_budget_rho=pref_budget_rho)
    pois = generate_pois(n_pois, seed, difficulty_delta=difficulty_delta)
    interactions = build_interaction_table(users, pois, seed, est_noise=est_noise,
                                           opp_cost=opp_cost, closure_prob=closure_prob)
    return users, pois, interactions


if __name__ == "__main__":
    u, p, inter = generate_simulation_instance(n_users=50, n_pois=20, seed=0)
    print("Users:", u.shape, "POIs:", p.shape, "Interactions:", inter.shape)
    print("corr(true_satisfaction, f_sat_hat) =", inter["true_satisfaction"].corr(inter["f_sat_hat"]))
