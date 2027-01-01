"""Sample Ratio Mismatch (SRM) detection and automated slice root-cause attribution."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.stats import chisquare

from causal_uplift_engine.schemas import SrmReport, SrmSliceResult


def _normalize_ratios(
    arms: list[int | str], expected_ratios: dict[int | str, float] | None
) -> dict[str, float]:
    if expected_ratios is None:
        equal = 1.0 / len(arms)
        return {str(a): equal for a in arms}
    total = float(sum(expected_ratios.values()))
    if total <= 0:
        raise ValueError("Expected ratios must sum to a positive number.")
    return {str(k): float(v) / total for k, v in expected_ratios.items()}


def detect_srm(
    df: pd.DataFrame,
    *,
    treatment_col: str = "treatment",
    expected_ratios: dict[int | str, float] | None = None,
    slice_cols: Sequence[str] = (),
    alpha: float = 0.001,
) -> SrmReport:
    """Run Pearson chi-square SRM test overall and pinpoint corrupted segment slices.

    Note: Production experimentation platforms (GrowthBook/Statsig/Microsoft) use a strict
    threshold such as alpha=0.001 (or 0.01) to avoid false alarms while immediately halting
    telemetry leaks.
    """
    if len(df) == 0:
        raise ValueError("Cannot run SRM detection on an empty dataframe.")

    counts_series = df[treatment_col].value_counts()
    arms = list(expected_ratios.keys()) if expected_ratios else sorted(counts_series.index.tolist())
    norm_ratios = _normalize_ratios(arms, expected_ratios)

    obs_counts = {str(a): int(counts_series.get(a, 0)) for a in arms}
    n_total = int(sum(obs_counts.values()))
    exp_counts = {k: ratio * n_total for k, ratio in norm_ratios.items()}

    f_obs = np.array([obs_counts[k] for k in norm_ratios], dtype=float)
    f_exp = np.array([exp_counts[k] for k in norm_ratios], dtype=float)
    chi2_val, p_val = chisquare(f_obs=f_obs, f_exp=f_exp)
    obs_ratios = {k: (v / n_total if n_total > 0 else 0.0) for k, v in obs_counts.items()}

    raw_slices: list[SrmSliceResult] = []
    for col in slice_cols:
        if col not in df.columns:
            continue
        for seg_val, sub in df.groupby(col, dropna=False):
            sub_counts = sub[treatment_col].value_counts()
            sub_obs = {str(a): int(sub_counts.get(a, 0)) for a in arms}
            sub_n = int(sum(sub_obs.values()))
            if sub_n < 25:
                continue
            sub_f_obs = np.array([sub_obs[k] for k in norm_ratios], dtype=float)
            sub_f_exp = np.array([norm_ratios[k] * sub_n for k in norm_ratios], dtype=float)
            s_chi2, s_p = chisquare(f_obs=sub_f_obs, f_exp=sub_f_exp)
            raw_slices.append(
                SrmSliceResult(
                    column=col,
                    segment_value=str(seg_val),
                    observed_counts=sub_obs,
                    expected_ratios=norm_ratios,
                    chi2_stat=float(s_chi2),
                    p_value=float(s_p),
                    adjusted_p_value=float(s_p),
                    passed=True,
                )
            )

    m = max(1, len(raw_slices))
    failing_slices: list[SrmSliceResult] = []
    for sl in sorted(raw_slices, key=lambda x: x.p_value):
        adj_p = min(1.0, sl.p_value * m)
        sl_passed = adj_p >= alpha
        if not sl_passed:
            failing_slices.append(
                sl.model_copy(update={"adjusted_p_value": adj_p, "passed": False})
            )

    return SrmReport(
        passed=bool(p_val >= alpha and len(failing_slices) == 0),
        chi2_stat=float(chi2_val),
        p_value=float(p_val),
        total_samples=n_total,
        observed_counts=obs_counts,
        expected_counts=exp_counts,
        observed_ratios=obs_ratios,
        expected_ratios=norm_ratios,
        failing_slices=failing_slices,
    )
