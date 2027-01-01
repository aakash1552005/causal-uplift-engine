"""TDD specification for Stage 1 Experimentation & Trust Engine."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from causal_uplift_engine.data.synthetic import generate_causal_dataset
from causal_uplift_engine.experiment.analyzer import analyze_experiment
from causal_uplift_engine.experiment.balance import audit_covariate_balance
from causal_uplift_engine.experiment.sequential import (
    compute_required_sample_size,
    run_msprt,
    run_sequential_trajectory,
)
from causal_uplift_engine.experiment.srm import detect_srm
from causal_uplift_engine.experiment.variance_reduction import run_cupac, run_cuped


def test_synthetic_dgp_generates_all_four_quadrants_and_pre_signal() -> None:
    df = generate_causal_dataset(n=6000, seed=42)
    assert len(df) == 6000
    assert {"treatment", "outcome", "revenue", "pre_outcome", "true_tau", "quadrant"}.issubset(
        df.columns
    )
    quadrants = set(df["quadrant"].unique())
    assert quadrants == {"persuadable", "sure_thing", "lost_cause", "sleeping_dog"}
    assert (df.loc[df["quadrant"] == "sleeping_dog", "true_tau"] < 0).all()
    assert (df.loc[df["quadrant"] == "persuadable", "true_tau"] > 0).all()


def test_srm_passes_balanced_and_pinpoints_corrupted_slice() -> None:
    rng = np.random.default_rng(7)
    n = 12000
    platforms = rng.choice(["android", "web", "ios_safari"], size=n, p=[0.4, 0.4, 0.2])
    treatment = rng.binomial(1, 0.5, size=n)

    balanced_df = pd.DataFrame({"treatment": treatment, "platform": platforms})
    res_ok = detect_srm(balanced_df, expected_ratios={0: 0.5, 1: 0.5}, slice_cols=["platform"])
    assert res_ok.passed is True
    assert res_ok.p_value > 0.05

    # Simulate iOS Safari dropping 30% of treatment events (diluted overall, catastrophic on slice)
    keep_mask = ~((platforms == "ios_safari") & (treatment == 1) & (rng.random(n) < 0.30))
    corrupted_df = balanced_df.loc[keep_mask].reset_index(drop=True)
    res_bad = detect_srm(corrupted_df, expected_ratios={0: 0.5, 1: 0.5}, slice_cols=["platform"])
    assert res_bad.passed is False
    assert len(res_bad.failing_slices) >= 1
    assert res_bad.failing_slices[0].segment_value == "ios_safari"
    assert res_bad.failing_slices[0].adjusted_p_value < 1e-6


def test_balance_audit_flags_confounding_and_trims() -> None:
    rct = generate_causal_dataset(n=4000, confounded=False, seed=11)
    obs = generate_causal_dataset(n=4000, confounded=True, seed=11)
    feature_cols = ["recency_days", "history_spend", "engagement_score", "tenure_months"]

    rct_audit = audit_covariate_balance(rct, feature_cols=feature_cols)
    obs_audit = audit_covariate_balance(obs, feature_cols=feature_cols)

    assert rct_audit.balanced is True
    assert rct_audit.max_abs_smd < 0.1
    assert len(rct_audit.propensity_bins) == 10
    assert obs_audit.balanced is False
    assert obs_audit.max_abs_smd > 0.15
    assert 0.0 < obs_audit.ess_ratio <= 1.0


def test_cuped_and_cupac_preserve_null_mean_and_reduce_variance() -> None:
    rng = np.random.default_rng(19)
    n = 5000
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = rng.normal(0.0, 1.0, size=n)
    pre_y = 2.0 * x1 + rng.normal(0.0, 0.5, size=n)
    nonlinear_signal = 3.0 * np.tanh(x1) + 2.0 * (x2**2 - 1.0)
    t = rng.binomial(1, 0.5, size=n)
    # Null A/A experiment (true treatment effect = 0)
    y_null = 10.0 + 0.7 * pre_y + nonlinear_signal + rng.normal(0.0, 1.0, size=n)

    cuped = run_cuped(y=y_null, treatment=t, pre_covariate=pre_y)
    cupac = run_cupac(
        y=y_null,
        treatment=t,
        pre_features=pd.DataFrame({"pre_y": pre_y, "x1": x1, "x2": x2}),
        n_splits=5,
        seed=19,
    )

    assert cuped.variance_reduction_pct > 15.0
    assert cupac.variance_reduction_pct > cuped.variance_reduction_pct
    assert abs(cuped.ate) < 3.0 * cuped.se
    assert abs(cupac.ate) < 3.0 * cupac.se


def test_msprt_controls_peeking_type1_error_under_continuous_monitoring() -> None:
    rng = np.random.default_rng(2027)
    n_sims = 300
    checkpoints = [int(50 * k) for k in range(1, 15)]
    naive_false_positives = 0
    msprt_false_positives = 0

    for _ in range(n_sims):
        t = rng.binomial(1, 0.5, size=checkpoints[-1])
        y = rng.normal(0.0, 1.0, size=checkpoints[-1])
        traj = run_sequential_trajectory(y=y, treatment=t, checkpoints=checkpoints, alpha=0.05)
        if any(pt.naive_significant for pt in traj.points):
            naive_false_positives += 1
        if any(pt.msprt_significant for pt in traj.points):
            msprt_false_positives += 1

    naive_rate = naive_false_positives / n_sims
    msprt_rate = msprt_false_positives / n_sims
    assert naive_rate > 0.10
    assert msprt_rate <= 0.05


def test_msprt_detects_real_lift_and_power_calculator() -> None:
    rng = np.random.default_rng(99)
    n = 6000
    t = rng.binomial(1, 0.5, size=n)
    y = 0.10 + 0.04 * t + rng.normal(0.0, 0.25, size=n)
    res = run_msprt(y=y, treatment=t, alpha=0.05)
    assert res.significant is True
    assert res.ci_low > 0.0
    assert res.ate == pytest.approx(0.04, abs=0.02)

    n_per_arm = compute_required_sample_size(baseline_std=0.5, mde=0.05, alpha=0.05, power=0.8)
    assert n_per_arm > 1000


def test_unified_experiment_analyzer_returns_complete_report() -> None:
    df = generate_causal_dataset(n=4000, seed=5)
    report = analyze_experiment(
        df=df,
        outcome_col="revenue",
        treatment_col="treatment",
        pre_outcome_col="pre_outcome",
        feature_cols=["recency_days", "history_spend", "engagement_score", "tenure_months"],
        slice_cols=["channel"],
    )
    assert report.srm.passed is True
    assert report.balance.balanced is True
    assert report.cupac.variance_reduction_pct >= report.cuped.variance_reduction_pct
