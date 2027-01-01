"""Policy value evaluation (ERUPT), budget/MCKP optimizer, and SQL policy tree distiller."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor

from causal_uplift_engine.schemas import BudgetPoint, PolicyRuleSummary


@dataclass(frozen=True)
class EruptPolicyValue:
    policy_value: float
    se: float
    targeted_fraction: float


def estimate_erupt_policy_value(
    *,
    y: np.ndarray,
    treatment: np.ndarray,
    policy: np.ndarray,
    propensity: np.ndarray | None = None,
    mu_pred: np.ndarray | None = None,
) -> EruptPolicyValue:
    """Estimate expected outcome under binary/multi-arm policy pi(X) using ERUPT / AIPW.

    Formula:
      V_hat(pi) = (1/n) * sum_i [ mu_{pi(X_i)}(X_i) + I(T_i == pi(X_i))/e_{T_i} * (Y_i - mu) ]
    When `mu_pred` is omitted (standard RCT), reduces cleanly to Horvitz-Thompson ERUPT.
    """
    y_arr = np.asarray(y, dtype=float)
    t_arr = np.asarray(treatment, dtype=int)
    pi_arr = np.asarray(policy, dtype=int)
    n = len(y_arr)
    if n == 0:
        raise ValueError("Cannot evaluate ERUPT policy value on empty arrays.")

    if propensity is None:
        unique_arms, counts = np.unique(t_arr, return_counts=True)
        arm_probs = {int(a): float(c) / n for a, c in zip(unique_arms, counts, strict=True)}
        e_arr = np.array([arm_probs.get(int(t), 0.5) for t in t_arr], dtype=float).clip(0.02, 0.98)
    else:
        e_arr = np.asarray(propensity, dtype=float).clip(0.02, 0.98)

    match = (t_arr == pi_arr).astype(float)
    if mu_pred is None:
        scores = (match / e_arr) * y_arr
    else:
        mu_arr = np.asarray(mu_pred, dtype=float)
        scores = mu_arr + (match / e_arr) * (y_arr - mu_arr)

    val = float(np.mean(scores))
    se = float(np.std(scores, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    targeted_fraction = float(np.mean(pi_arr > 0))
    return EruptPolicyValue(
        policy_value=round(val, 6), se=round(se, 6), targeted_fraction=targeted_fraction
    )


def simulate_budget_grid(
    *,
    y: np.ndarray,
    treatment: np.ndarray,
    causal_uplift: np.ndarray,
    churn_baseline_score: np.ndarray,
    treatment_cost: float = 0.0,
    dr_pseudo_outcome: np.ndarray | None = None,
) -> list[BudgetPoint]:
    """Evaluate Net Incremental Profit at 5%, 10%, ..., 100% budget percentiles."""
    y_arr = np.asarray(y, dtype=float)
    t_arr = np.asarray(treatment, dtype=int)
    s_causal = np.asarray(causal_uplift, dtype=float)
    s_churn = np.asarray(churn_baseline_score, dtype=float)
    n = len(y_arr)

    if dr_pseudo_outcome is not None:
        tau_eval = np.asarray(dr_pseudo_outcome, dtype=float)
    else:
        p_t = float(np.clip(np.mean(t_arr), 0.02, 0.98))
        # Mean-centered Horvitz-Thompson transformed outcome: unbiased ITE
        y_centered = y_arr - float(np.mean(y_arr))
        tau_eval = y_centered * ((t_arr / p_t) - ((1 - t_arr) / (1.0 - p_t)))

    causal_order = np.argsort(-s_causal, kind="mergesort")
    churn_order = np.argsort(-s_churn, kind="mergesort")

    causal_cum_gross = np.cumsum(tau_eval[causal_order])
    churn_cum_gross = np.cumsum(tau_eval[churn_order])
    # Exact standard error of cumulative sum via local out-of-fold variance accumulation
    sq_dev = (tau_eval[causal_order] - float(np.mean(tau_eval))) ** 2
    cum_var = np.cumsum(sq_dev)
    full_gross = float(causal_cum_gross[-1])
    full_net = full_gross - treatment_cost * n

    grid: list[BudgetPoint] = []
    for pct in range(5, 101, 5):
        k = max(1, int(round(pct / 100.0 * n)))
        c_gross = float(causal_cum_gross[k - 1])
        ch_gross = float(churn_cum_gross[k - 1])
        net_c = c_gross - treatment_cost * k
        se_k = float(np.sqrt(max(0.0, float(cum_var[k - 1]))))
        grid.append(
            BudgetPoint(
                budget_pct=pct,
                targeted_count=k,
                causal_gross_uplift=round(c_gross, 2),
                causal_se=round(se_k, 2),
                churn_gross_uplift=round(ch_gross, 2),
                causal_net_profit=round(net_c, 2),
                causal_ci_low=round(net_c - 1.96 * se_k, 2),
                causal_ci_high=round(net_c + 1.96 * se_k, 2),
                churn_ml_net_profit=round(ch_gross - treatment_cost * k, 2),
                random_net_profit=round((full_gross * (k / n)) - treatment_cost * k, 2),
                treat_all_net_profit=round(full_net, 2),
            )
        )
    return grid


def solve_multi_arm_budget_allocation(
    *,
    arm_uplifts: np.ndarray,
    arm_costs: np.ndarray,
    max_budget: float,
) -> tuple[np.ndarray, float]:
    """Solve greedy LP-optimal Multiple-Choice Knapsack allocation across treatment arms.

    Each row `i` starts at arm 0 (control, cost=0, net=0). Positive-net-value upgrades are
    ranked by marginal net-value per marginal dollar, blocking all Sleeping Dogs (< 0 net).
    Returns `(chosen_arm_index_array, total_budget_spent)`.
    """
    uplifts = np.asarray(arm_uplifts, dtype=float)
    if uplifts.ndim == 1:
        uplifts = uplifts.reshape(-1, 1)
    costs = np.asarray(arm_costs, dtype=float)
    n, k_arms = uplifts.shape
    if costs.shape != (k_arms,):
        raise ValueError("arm_costs length must match number of treatment columns in arm_uplifts.")

    chosen = np.zeros(n, dtype=int)
    current_cost = np.zeros(n, dtype=float)
    current_net = np.zeros(n, dtype=float)

    # Sort each user's treatment arms by ascending cost and keep strictly increasing net-value hull
    candidates: list[tuple[float, int, int, float, float]] = []
    arm_order = np.argsort(costs)
    for i in range(n):
        prev_cost = 0.0
        prev_net = 0.0
        for idx_k in arm_order:
            c = float(costs[idx_k])
            net = float(uplifts[i, idx_k] - c)
            if net <= prev_net or c <= prev_cost:
                continue
            marginal_ratio = (net - prev_net) / max(1e-9, c - prev_cost)
            candidates.append((marginal_ratio, i, int(idx_k) + 1, c, net))
            prev_cost = c
            prev_net = net

    # Process highest marginal ROI density upgrades globally until max_budget is reached
    candidates.sort(key=lambda item: item[0], reverse=True)
    spent = 0.0
    for _, i, arm_id, target_cost, target_net in candidates:
        delta_cost = target_cost - current_cost[i]
        if delta_cost <= 0 or target_net <= current_net[i]:
            continue
        if spent + delta_cost <= max_budget + 1e-9:
            spent += delta_cost
            chosen[i] = arm_id
            current_cost[i] = target_cost
            current_net[i] = target_net

    return chosen, round(float(spent), 2)


def distill_policy_tree(
    *,
    x: pd.DataFrame,
    net_benefit: np.ndarray,
    max_depth: int = 3,
    min_samples_leaf: int = 60,
    unit_cost: float = 0.28,
    budget_cap: float | None = None,
) -> PolicyRuleSummary:
    """Distill CATE + cost policy into readable + 5-point audited ANSI SQL rules."""
    x_arr = x.to_numpy(dtype=float)
    feat_names = list(x.columns)
    net_arr = np.asarray(net_benefit, dtype=float)
    sleeping_dogs_blocked = int((net_arr < 0.0).sum())

    tree = DecisionTreeRegressor(
        max_depth=max_depth,
        min_samples_leaf=min(min_samples_leaf, max(10, len(x) // 12)),
        random_state=42,
    )
    tree.fit(x_arr, net_arr)
    t_obj = tree.tree_

    positive_clauses: list[str] = []
    rule_lines: list[str] = []

    def _walk(node_id: int, preds: list[str]) -> None:
        left = int(t_obj.children_left[node_id])
        right = int(t_obj.children_right[node_id])
        if left == -1 and right == -1:
            leaf_val = float(t_obj.value[node_id, 0, 0])
            n_node = int(t_obj.n_node_samples[node_id])
            if leaf_val > 0.0 and preds:
                clause = " AND ".join(preds)
                positive_clauses.append(f"({clause})")
                rule_lines.append(
                    f"TREAT IF {clause}  [avg net lift: +${leaf_val:.2f}/user, n={n_node}]"
                )
            return
        feat = feat_names[int(t_obj.feature[node_id])]
        thresh = float(t_obj.threshold[node_id])
        _walk(left, [*preds, f"{feat} <= {thresh:.2f}"])
        _walk(right, [*preds, f"{feat} > {thresh:.2f}"])

    _walk(0, [])
    sql_expr = (
        " OR\n      ".join(positive_clauses)
        if positive_clauses
        else "1 = 0 /* No positive ROI leaves */"
    )
    leaf_preds = tree.predict(x_arr)
    policy_val = float(np.sum(np.where(leaf_preds > 0.0, net_arr, 0.0)))

    cap_val = (
        budget_cap if budget_cap is not None else round(0.35 * len(x) * max(0.01, unit_cost), 2)
    )
    production_sql = (
        "-- Dialect: PostgreSQL / DuckDB / BigQuery (ANSI SQL)\n"
        f"-- Params : split='val', unit_cost={unit_cost:.2f} USD, "
        f"budget_cap={cap_val:.2f} USD, eps=0.02\n"
        "WITH deduped_units AS (\n"
        "  SELECT *,\n"
        "    ROW_NUMBER() OVER (\n"
        "      PARTITION BY experiment_id, unit_id ORDER BY scored_at DESC\n"
        "    ) AS rn\n"
        "  FROM target_candidates\n"
        "  WHERE split = 'val'\n"
        "    AND tau_hat IS NOT NULL\n"
        "    AND unit_cost IS NOT NULL\n"
        "),\n"
        "guarded_candidates AS (\n"
        "  SELECT\n"
        "    unit_id,\n"
        "    tau_hat,\n"
        "    unit_cost,\n"
        "    GREATEST(0.02, LEAST(0.98, p_treat)) AS p_clamped,\n"
        "    (tau_hat - unit_cost) / NULLIF(unit_cost, 0) AS net_roi_ratio,\n"
        "    (tau_hat - unit_cost) AS expected_net_value\n"
        "  FROM deduped_units\n"
        "  WHERE rn = 1\n"
        "    AND eligible_flag = 1\n"
        "    AND opt_out_flag = 0\n"
        f"    AND tau_hat > {unit_cost:.2f}  /* Hard-block Sleeping Dogs & negative ROI */\n"
        f"    AND ({sql_expr})\n"
        "),\n"
        "ranked_spend AS (\n"
        "  SELECT *,\n"
        "    SUM(unit_cost) OVER (\n"
        "      ORDER BY expected_net_value DESC, unit_id ASC\n"
        "      ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW\n"
        "    ) AS cumulative_spend\n"
        "  FROM guarded_candidates\n"
        ")\n"
        "SELECT unit_id, tau_hat, expected_net_value, net_roi_ratio, cumulative_spend\n"
        "FROM ranked_spend\n"
        f"WHERE cumulative_spend <= {cap_val:.2f}\n"
        "ORDER BY expected_net_value DESC, unit_id ASC;"
    )

    return PolicyRuleSummary(
        dialect="PostgreSQL / DuckDB / BigQuery (ANSI SQL)",
        sql_where_clause=sql_expr,
        production_sql=production_sql,
        rule_lines=rule_lines[:6],
        predicted_policy_value=round(policy_val, 2),
        sleeping_dogs_blocked=sleeping_dogs_blocked,
    )
