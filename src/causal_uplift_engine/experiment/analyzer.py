"""Unified Experimentation Health, Variance Reduction & Sequential Inference orchestrator."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from causal_uplift_engine.experiment.balance import audit_covariate_balance
from causal_uplift_engine.experiment.sequential import run_msprt
from causal_uplift_engine.experiment.srm import detect_srm
from causal_uplift_engine.experiment.variance_reduction import run_cupac, run_cuped, run_raw_ab
from causal_uplift_engine.schemas import ExperimentReport


def analyze_experiment(
    df: pd.DataFrame,
    *,
    outcome_col: str = "outcome",
    treatment_col: str = "treatment",
    pre_outcome_col: str | None = "pre_outcome",
    feature_cols: Sequence[str] = (),
    slice_cols: Sequence[str] = (),
    expected_ratios: dict[int | str, float] | None = None,
    alpha: float = 0.05,
) -> ExperimentReport:
    """Run complete Stage-1 Experimentation Trust & Power audit on an A/B dataframe."""
    srm_report = detect_srm(
        df,
        treatment_col=treatment_col,
        expected_ratios=expected_ratios,
        slice_cols=slice_cols,
    )
    balance_report = audit_covariate_balance(
        df,
        feature_cols=feature_cols,
        treatment_col=treatment_col,
    )

    y = df[outcome_col]
    t = df[treatment_col]
    raw_est = run_raw_ab(y, t, alpha=alpha)

    if pre_outcome_col and pre_outcome_col in df.columns:
        cuped_est = run_cuped(y, t, df[pre_outcome_col], alpha=alpha)
    else:
        cuped_est = raw_est.model_copy(update={"method": "cuped"})

    cupac_cols = list(
        dict.fromkeys(c for c in [*feature_cols, pre_outcome_col] if c and c in df.columns)
    )
    if cupac_cols:
        cupac_est = run_cupac(y, t, df[cupac_cols], alpha=alpha)
    else:
        cupac_est = cuped_est.model_copy(update={"method": "cupac"})

    seq_res = run_msprt(y, t, alpha=alpha)

    return ExperimentReport(
        n_total=len(df),
        outcome_col=outcome_col,
        treatment_col=treatment_col,
        srm=srm_report,
        balance=balance_report,
        raw_estimate=raw_est,
        cuped=cuped_est,
        cupac=cupac_est,
        sequential=seq_res,
        recommended_daily_days_saved_pct=cupac_est.sample_size_savings_pct,
    )
