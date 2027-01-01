"""Always-valid mSPRT sequential hypothesis testing and power/MDE sample size estimation."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.stats import t as student_t

from causal_uplift_engine.schemas import SequentialPoint, SequentialResult, SequentialTrajectory


def _msprt_core(
    y0: np.ndarray,
    y1: np.ndarray,
    *,
    alpha: float = 0.05,
    prior_ratio: float = 0.05,
    running_max_lambda: float = 0.0,
) -> tuple[float, float, float, float, float, float, float, float]:
    n0, n1 = len(y0), len(y1)
    if n0 < 5 or n1 < 5:
        return 0.0, 0.0, 1.0, 1.0, 1.0, -np.inf, np.inf, 1.0

    m0, m1 = float(np.mean(y0)), float(np.mean(y1))
    s0 = float(np.var(y0, ddof=1))
    s1 = float(np.var(y1, ddof=1))
    # Small-sample t-variance safeguard prevents premature variance underestimation
    v0 = s0 / max(1, n0 - 2)
    v1 = s1 / max(1, n1 - 2)
    se2 = max(1e-12, v0 + v1)
    se = float(np.sqrt(se2))
    ate = m1 - m0

    # Naive Welch p-value (unsafe for peeking)
    denom = ((s0 / n0) ** 2) / max(1, n0 - 1) + ((s1 / n1) ** 2) / max(1, n1 - 1)
    naive_se = float(np.sqrt(max(1e-12, s0 / n0 + s1 / n1)))
    df = ((s0 / n0 + s1 / n1) ** 2) / denom if denom > 0 else n0 + n1 - 2
    naive_p = float(2.0 * student_t.sf(abs(ate) / naive_se, df=df))

    # Scale-invariant normal mixing prior tau^2 = prior_ratio * pooled_outcome_variance
    pooled_var = max(1e-12, ((n0 - 1) * s0 + (n1 - 1) * s1) / max(1, n0 + n1 - 2))
    tau2 = max(1e-12, prior_ratio * pooled_var)

    # Mixture likelihood ratio Lambda (Johari et al. mSPRT)
    log_lambda = 0.5 * np.log(se2 / (se2 + tau2)) + ((ate**2) * tau2) / (2.0 * se2 * (se2 + tau2))
    lam = float(np.exp(min(log_lambda, 80.0)))
    max_lam = max(running_max_lambda, lam)
    always_valid_p = min(1.0, 1.0 / max(max_lam, 1.0))

    # Always-valid two-sided confidence interval radius
    margin_term = 2.0 * np.log(1.0 / alpha) + np.log((se2 + tau2) / se2)
    half_width = float(np.sqrt(se2 * (se2 + tau2) / tau2 * max(0.0, margin_term)))

    return ate, se, naive_p, lam, always_valid_p, ate - half_width, ate + half_width, max_lam


def run_msprt(
    y: np.ndarray | pd.Series,
    treatment: np.ndarray | pd.Series,
    *,
    alpha: float = 0.05,
    prior_ratio: float = 0.05,
) -> SequentialResult:
    """Compute always-valid mixture Sequential Probability Ratio Test at current sample size."""
    y_arr = np.asarray(y, dtype=float)
    t_arr = np.asarray(treatment, dtype=int)
    y0 = y_arr[t_arr == 0]
    y1 = y_arr[t_arr == 1]

    ate, se, naive_p, lam, av_p, ci_low, ci_high, _ = _msprt_core(
        y0, y1, alpha=alpha, prior_ratio=prior_ratio
    )
    return SequentialResult(
        n_total=len(y_arr),
        n_control=len(y0),
        n_treated=len(y1),
        ate=round(ate, 6),
        se=round(se, 6),
        naive_p_value=float(naive_p),
        naive_significant=bool(naive_p < alpha),
        msprt_lambda=round(lam, 4),
        always_valid_p_value=float(av_p),
        ci_low=round(ci_low, 6),
        ci_high=round(ci_high, 6),
        significant=bool(av_p <= alpha),
    )


def run_sequential_trajectory(
    y: np.ndarray | pd.Series,
    treatment: np.ndarray | pd.Series,
    *,
    checkpoints: Sequence[int],
    alpha: float = 0.05,
    prior_ratio: float = 0.05,
) -> SequentialTrajectory:
    """Evaluate peeking checkpoints step-by-step comparing naive t-test vs always-valid mSPRT."""
    y_arr = np.asarray(y, dtype=float)
    t_arr = np.asarray(treatment, dtype=int)
    points: list[SequentialPoint] = []
    running_max = 1.0
    ever_rejected = False

    for cp in sorted(set(checkpoints)):
        n_cut = min(cp, len(y_arr))
        y_sub = y_arr[:n_cut]
        t_sub = t_arr[:n_cut]
        y0 = y_sub[t_sub == 0]
        y1 = y_sub[t_sub == 1]
        ate, _, naive_p, lam, av_p, ci_low, ci_high, running_max = _msprt_core(
            y0,
            y1,
            alpha=alpha,
            prior_ratio=prior_ratio,
            running_max_lambda=running_max,
        )
        if av_p <= alpha:
            ever_rejected = True
        points.append(
            SequentialPoint(
                step_n=n_cut,
                ate=round(ate, 6),
                naive_p_value=float(naive_p),
                naive_significant=bool(naive_p < alpha),
                msprt_lambda=round(lam, 4),
                always_valid_p_value=float(av_p),
                msprt_significant=ever_rejected,
                ci_low=round(ci_low, 6),
                ci_high=round(ci_high, 6),
            )
        )

    return SequentialTrajectory(alpha=alpha, points=points)


def compute_required_sample_size(
    *,
    baseline_std: float,
    mde: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int:
    """Calculate required sample size per arm (two-sided normal approximation)."""
    if baseline_std <= 0 or mde <= 0:
        raise ValueError("baseline_std and mde must be strictly positive.")
    z_alpha = float(norm.ppf(1.0 - alpha / 2.0))
    z_beta = float(norm.ppf(power))
    n_arm = 2.0 * ((z_alpha + z_beta) ** 2) * (baseline_std**2) / (mde**2)
    return int(np.ceil(n_arm))
