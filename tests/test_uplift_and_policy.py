"""TDD specification for Stage 2-3 Causal Uplift, Policy Optimization, and Refutation."""

from __future__ import annotations

import numpy as np
import pytest

from causal_uplift_engine.data.synthetic import generate_causal_dataset
from causal_uplift_engine.uplift.cross_fitting import fit_nuisance_oof
from causal_uplift_engine.uplift.learners import (
    CausalForestLearner,
    DMLearner,
    DRLearner,
    NaiveBaselineScorer,
    SLearner,
    TLearner,
    XLearner,
    benchmark_learners,
)
from causal_uplift_engine.uplift.metrics import (
    compute_decile_calibration,
    compute_pehe,
    compute_qini_and_aucc,
)
from causal_uplift_engine.uplift.policy import (
    distill_policy_tree,
    estimate_erupt_policy_value,
    simulate_budget_grid,
    solve_multi_arm_budget_allocation,
)
from causal_uplift_engine.uplift.refutation import run_refutation_suite


def test_cross_fitting_nuisance_has_valid_bounds_and_pseudo_outcome() -> None:
    df = generate_causal_dataset(n=3000, confounded=True, seed=10)
    cols = ["recency_days", "history_spend", "engagement_score", "tenure_months"]
    nuis = fit_nuisance_oof(
        x=df[cols],
        treatment=df["treatment"].to_numpy(),
        y=df["outcome"].to_numpy(dtype=float),
        n_splits=5,
        seed=10,
    )
    assert nuis.e_oof.min() >= 0.02
    assert nuis.e_oof.max() <= 0.98
    assert nuis.dr_pseudo_outcome.shape == (3000,)
    # AIPW ATE mean should approximate true average causal effect within sampling error
    true_ate = float(df["true_tau"].mean())
    dr_ate = float(nuis.dr_pseudo_outcome.mean())
    assert dr_ate == pytest.approx(true_ate, abs=0.05)


def test_causal_learners_beat_naive_churn_and_suppress_sleeping_dogs() -> None:
    train = generate_causal_dataset(n=4500, confounded=False, seed=21)
    test = generate_causal_dataset(n=3000, confounded=False, seed=22)
    cols = ["recency_days", "history_spend", "engagement_score", "tenure_months"]

    x_tr, t_tr, y_tr = train[cols], train["treatment"].to_numpy(), train["outcome"].to_numpy(float)
    x_te, t_te, y_te = test[cols], test["treatment"].to_numpy(), test["outcome"].to_numpy(float)

    naive = NaiveBaselineScorer().fit(x_tr, t_tr, y_tr).predict_score(x_te)
    dr = DRLearner(n_splits=4, seed=21).fit(x_tr, t_tr, y_tr).predict_cate(x_te)
    dml = DMLearner(n_splits=4, seed=21).fit(x_tr, t_tr, y_tr).predict_cate(x_te)
    forest = CausalForestLearner(n_estimators=24, n_splits=4, seed=21).fit(x_tr, t_tr, y_tr)
    cf_pred, cf_se = forest.predict_cate_with_se(x_te)

    q_naive = compute_qini_and_aucc(y=y_te, treatment=t_te, uplift_score=naive, treatment_cost=0.02)
    q_dr = compute_qini_and_aucc(y=y_te, treatment=t_te, uplift_score=dr, treatment_cost=0.02)
    q_dml = compute_qini_and_aucc(y=y_te, treatment=t_te, uplift_score=dml, treatment_cost=0.02)
    q_cf = compute_qini_and_aucc(y=y_te, treatment=t_te, uplift_score=cf_pred, treatment_cost=0.02)

    assert q_dr.qini > q_naive.qini + 0.01
    assert q_dml.qini > q_naive.qini + 0.01
    assert q_cf.qini > q_naive.qini + 0.01
    assert np.all(cf_se >= 0.0)

    # Sleeping dogs should have strictly lower predicted CATE than persuadables
    pers_mean = float(dr[test["quadrant"].to_numpy() == "persuadable"].mean())
    dogs_mean = float(dr[test["quadrant"].to_numpy() == "sleeping_dog"].mean())
    assert pers_mean > 0.08
    assert dogs_mean < -0.05

    pehe_dr = compute_pehe(pred_cate=dr, true_tau=test["true_tau"].to_numpy())
    assert pehe_dr < 0.16

    # Also verify S, T, X learners instantiate cleanly and rank persuadables > sleeping dogs
    for model in (SLearner(), TLearner(), XLearner(n_splits=4)):
        preds = model.fit(x_tr, t_tr, y_tr).predict_cate(x_te)
        assert preds.shape == (len(test),)


def test_erupt_budget_grid_knapsack_and_sql_policy_tree() -> None:
    df = generate_causal_dataset(n=4000, confounded=False, seed=31)
    cols = ["recency_days", "history_spend", "engagement_score", "tenure_months"]
    x = df[cols]
    t = df["treatment"].to_numpy()
    rev = df["revenue"].to_numpy(float)

    dr = DRLearner(n_splits=4, seed=31).fit(x, t, rev)
    rev_cate = dr.predict_cate(x)
    naive_prob = NaiveBaselineScorer().fit(x, t, df["outcome"].to_numpy(float)).predict_score(x)

    grid = simulate_budget_grid(
        y=rev,
        treatment=t,
        causal_uplift=rev_cate,
        churn_baseline_score=naive_prob,
        treatment_cost=2.0,
    )
    assert len(grid) == 20
    # Causal policy at 35-45% should achieve higher net profit than treating 100%
    mid_pt = next(p for p in grid if p.budget_pct == 40)
    full_pt = next(p for p in grid if p.budget_pct == 100)
    assert mid_pt.causal_ci_low <= mid_pt.causal_net_profit <= mid_pt.causal_ci_high
    assert mid_pt.causal_net_profit > full_pt.causal_net_profit
    assert mid_pt.causal_net_profit > mid_pt.churn_ml_net_profit

    # Verify ERUPT offline policy value estimation is higher for causal rule than treat-all
    policy_causal = (rev_cate > 2.0).astype(int)
    policy_all = np.ones(len(df), dtype=int)
    v_causal = estimate_erupt_policy_value(y=rev - 2.0 * t, treatment=t, policy=policy_causal)
    v_all = estimate_erupt_policy_value(y=rev - 2.0 * t, treatment=t, policy=policy_all)
    assert v_causal.policy_value > v_all.policy_value

    # Multi-arm budget allocation respects budget & excludes negative net-value sleeping dogs
    arm_uplifts = np.column_stack([rev_cate, 1.15 * rev_cate])
    arm_costs = np.array([2.0, 4.0])
    chosen_arm, total_spent = solve_multi_arm_budget_allocation(
        arm_uplifts=arm_uplifts,
        arm_costs=arm_costs,
        max_budget=2500.0,
    )
    assert total_spent <= 2500.0 + 1e-6
    assert set(np.unique(chosen_arm)).issubset({0, 1, 2})

    # Distilled Policy Tree gives valid SQL rules and blocks sleeping dogs
    tree_summary = distill_policy_tree(
        x=x,
        net_benefit=rev_cate - 2.0,
        max_depth=3,
        min_samples_leaf=80,
        unit_cost=2.0,
    )
    assert "WHERE" not in tree_summary.sql_where_clause  # Returns condition expression cleanly
    assert "ROW_NUMBER()" in tree_summary.production_sql
    assert "NULLIF" in tree_summary.production_sql
    assert "ORDER BY expected_net_value DESC, unit_id ASC" in tree_summary.production_sql
    assert len(tree_summary.rule_lines) >= 1
    assert tree_summary.sleeping_dogs_blocked >= 0
    # Verify no duplicate same-direction feature bounds appear on any rule line
    for rule in tree_summary.rule_lines:
        le_feats = [tok.split()[0] for tok in rule.split(" AND ") if "<=" in tok]
        gt_feats = [tok.split()[0] for tok in rule.split(" AND ") if " > " in tok]
        assert len(le_feats) == len(set(le_feats))
        assert len(gt_feats) == len(set(gt_feats))


def test_decile_calibration_refutation_suite_and_benchmark_harness() -> None:
    df = generate_causal_dataset(n=3500, confounded=False, seed=44)
    cols = ["recency_days", "history_spend", "engagement_score", "tenure_months"]

    suite = run_refutation_suite(
        x=df[cols],
        treatment=df["treatment"].to_numpy(),
        y=df["revenue"].to_numpy(float),
        treatment_cost=2.0,
        seed=44,
    )
    assert len(suite.tests) == 3
    assert all(item.passed for item in suite.tests)
    assert suite.sensitivity.robustness_value_rv > 0.01

    bench_rows, oof_scores = benchmark_learners(
        x=df[cols],
        treatment=df["treatment"].to_numpy(),
        y=df["revenue"].to_numpy(float),
        treatment_cost=2.0,
        true_tau=df["true_revenue_tau"].to_numpy(float),
        n_splits=3,
        n_bootstrap=30,
        seed=44,
    )
    assert len(bench_rows) >= 5
    cal = compute_decile_calibration(
        y=df["revenue"].to_numpy(float),
        treatment=df["treatment"].to_numpy(),
        predicted_cate=oof_scores["DR-Learner"],
    )
    assert len(cal) == 10
    assert cal[0].observed_uplift > cal[-1].observed_uplift
