
import numpy as np
import pandas as pd

DEFAULT_WEIGHTS = {"rel": 0.35, "sat": 0.35, "rev": 0.20, "cost": 0.10}


def _normalize01(x: np.ndarray) -> np.ndarray:
    lo, hi = np.min(x), np.max(x)
    if hi - lo < 1e-9:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


def hasmo_score(interactions: pd.DataFrame, weights: dict = None) -> pd.Series:
    w = weights or DEFAULT_WEIGHTS
    rev_norm = _normalize01(interactions["revenue"].values)
    cost_norm = _normalize01(interactions["cost"].values)
    score = (
        w["rel"] * interactions["f_rel_hat"].values
        + w["sat"] * interactions["f_sat_hat"].values
        + w["rev"] * rev_norm
        - w["cost"] * cost_norm
    )
    return pd.Series(score, index=interactions.index)


def greedy_topk_selection(interactions: pd.DataFrame, users: pd.DataFrame, score_col: str,
                           top_k: int = 5) -> pd.DataFrame:
    budgets = users.set_index("User_ID")["Budget_USD"]
    time_budgets = users.set_index("User_ID")["Time_Budget_Days"] * 8.0

    selected_rows = []
    for user_id, group in interactions.groupby("User_ID"):
        b_remaining = budgets[user_id]
        t_remaining = time_budgets[user_id]
        n_selected = 0
        g = group.sort_values(score_col, ascending=False, kind="stable")
        for _, row in g.iterrows():
            if n_selected >= top_k:
                break
            if row["price"] <= b_remaining and row["visit_time"] <= t_remaining:
                selected_rows.append(row)
                b_remaining -= row["price"]
                t_remaining -= row["visit_time"]
                n_selected += 1
    return pd.DataFrame(selected_rows)


def weight_sensitivity_sweep(users, interactions, sat_weight_grid=np.linspace(0.0, 1.0, 11), top_k=5):
    rows = []
    for lam_sat in sat_weight_grid:
        remaining = 1.0 - lam_sat
        w = {"rel": remaining / 3, "sat": lam_sat, "rev": remaining / 3, "cost": remaining / 3}
        scores = hasmo_score(interactions, w)
        sel = greedy_topk_selection(interactions.assign(_score=scores), users, "_score", top_k=top_k)
        if len(sel) == 0:
            continue
        rows.append({
            "lambda_sat": lam_sat,
            "mean_true_relevance_prob": sel["true_relevance_prob"].mean(),
            "mean_true_satisfaction": sel["true_satisfaction"].mean(),
            "mean_revenue": sel["revenue"].mean(),
            "mean_cost": sel["cost"].mean(),
        })
    return pd.DataFrame(rows)



def _evaluate_weight_vector(w_vec, users, interactions, top_k=5):
    w = {"rel": w_vec[0], "sat": w_vec[1], "rev": w_vec[2], "cost": w_vec[3]}
    scores = hasmo_score(interactions, w)
    sel = greedy_topk_selection(interactions.assign(_score=scores), users, "_score", top_k=top_k)
    if len(sel) == 0:
        return np.array([0.0, 0.0, 0.0, 1.0])
    return np.array([
        sel["true_relevance_prob"].mean(),
        sel["true_satisfaction"].mean(),
        sel["revenue"].mean() / (interactions["revenue"].max() + 1e-9),
        sel["cost"].mean() / (interactions["cost"].max() + 1e-9),
    ])


def _dominates(obj_a, obj_b):
    a = np.array([obj_a[0], obj_a[1], obj_a[2], -obj_a[3]])
    b = np.array([obj_b[0], obj_b[1], obj_b[2], -obj_b[3]])
    return np.all(a >= b) and np.any(a > b)


def _fast_non_dominated_front(objectives):
    n = len(objectives)
    front = []
    for i in range(n):
        dominated = False
        for j in range(n):
            if i != j and _dominates(objectives[j], objectives[i]):
                dominated = True
                break
        if not dominated:
            front.append(i)
    return front


def run_mini_nsga2(users, interactions, pop_size=30, generations=15, seed=0, top_k=5):
    rng = np.random.default_rng(seed)
    population = rng.dirichlet(alpha=[1, 1, 1, 1], size=pop_size)

    for _ in range(generations):
        objectives = [_evaluate_weight_vector(w, users, interactions, top_k) for w in population]
        front_idx = _fast_non_dominated_front(objectives)
        parents = population[front_idx] if len(front_idx) > 0 else population
        children = []
        for _ in range(pop_size):
            p = parents[rng.integers(0, len(parents))]
            mutation = rng.normal(0, 0.08, size=4)
            child = np.clip(p + mutation, 1e-3, None)
            child = child / child.sum()
            children.append(child)
        population = np.array(children)

    objectives = [_evaluate_weight_vector(w, users, interactions, top_k) for w in population]
    front_idx = _fast_non_dominated_front(objectives)
    result = pd.DataFrame(population[front_idx], columns=["lambda_rel", "lambda_sat", "lambda_rev", "lambda_cost"])
    obj_arr = np.array(objectives)[front_idx]
    result["mean_relevance"] = obj_arr[:, 0]
    result["mean_satisfaction"] = obj_arr[:, 1]
    result["mean_revenue_norm"] = obj_arr[:, 2]
    result["mean_cost_norm"] = obj_arr[:, 3]
    return result


if __name__ == "__main__":
    from data_generation import generate_simulation_instance
    users, pois, inter = generate_simulation_instance(50, 20, seed=0)
    s = hasmo_score(inter)
    sel = greedy_topk_selection(inter.assign(_score=s), users, "_score", top_k=5)
    print("Selected rows:", len(sel), "mean satisfaction:", sel["true_satisfaction"].mean())
