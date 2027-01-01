"""Automated causal refutation tests and Omitted Variable Bias sensitivity bounds."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from causal_uplift_engine.schemas import RefutationItem, SensitivitySummary
from causal_uplift_engine.uplift.cross_fitting import fit_nuisance_oof


@dataclass(frozen=True)
class RefutationSuiteResult:
    tests: list[RefutationItem]
    sensitivity: SensitivitySummary


def _estimate_dr_ate(x: np.ndarray, t: np.ndarray, y: np.ndarray, seed: int) -> tuple[float, float]:
    nuis = fit_nuisance_oof(x, t, y, n_splits=3, seed=seed)
    dr = nuis.dr_pseudo_outcome
    ate = float(np.mean(dr))
    se = float(np.std(dr, ddof=1) / np.sqrt(len(dr)))
    return ate, se


def run_refutation_suite(
    *,
    x: pd.DataFrame | np.ndarray,
    treatment: np.ndarray,
    y: np.ndarray,
    treatment_cost: float = 0.0,
    seed: int = 42,
) -> RefutationSuiteResult:
    """Run Placebo Treatment, Random Common Cause, Subset refuters & OVB Sensitivity bound."""
    x_arr = x.to_numpy(dtype=float) if isinstance(x, pd.DataFrame) else np.asarray(x, dtype=float)
    t_arr = np.asarray(treatment, dtype=int)
    y_arr = np.asarray(y, dtype=float)
    rng = np.random.default_rng(seed)

    base_ate, base_se = _estimate_dr_ate(x_arr, t_arr, y_arr, seed=seed)
    net_ate = base_ate - treatment_cost

    # 1. Placebo Treatment Refuter: permuting T must collapse estimated ATE near zero
    t_placebo = rng.permutation(t_arr)
    placebo_ate, placebo_se = _estimate_dr_ate(x_arr, t_placebo, y_arr, seed=seed + 1)
    z_placebo = abs(placebo_ate) / max(1e-9, placebo_se)
    placebo_p = float(2.0 * (1.0 - 0.5 * (1.0 + math.erf(z_placebo / math.sqrt(2.0)))))
    placebo_passed = abs(placebo_ate) < max(0.35 * abs(base_ate), 2.8 * placebo_se)

    # 2. Random Common Cause Refuter: adding random confounder feature must leave ATE invariant
    rand_col = rng.normal(0.0, 1.0, size=(len(y_arr), 1))
    rcc_ate, rcc_se = _estimate_dr_ate(np.hstack([x_arr, rand_col]), t_arr, y_arr, seed=seed + 2)
    diff_rcc = abs(rcc_ate - base_ate)
    z_rcc = diff_rcc / max(1e-9, np.sqrt(base_se**2 + rcc_se**2))
    rcc_p = float(2.0 * (1.0 - 0.5 * (1.0 + math.erf(z_rcc / math.sqrt(2.0)))))
    rcc_passed = diff_rcc <= max(0.15 * abs(base_ate), 2.5 * base_se)

    # 3. Data Subset Refuter (80% subsample stability)
    sub_idx = rng.choice(len(y_arr), size=int(0.8 * len(y_arr)), replace=False)
    sub_ate, sub_se = _estimate_dr_ate(
        x_arr[sub_idx], t_arr[sub_idx], y_arr[sub_idx], seed=seed + 3
    )
    diff_sub = abs(sub_ate - base_ate)
    z_sub = diff_sub / max(1e-9, np.sqrt(base_se**2 + sub_se**2))
    sub_p = float(2.0 * (1.0 - 0.5 * (1.0 + math.erf(z_sub / math.sqrt(2.0)))))
    sub_passed = diff_sub <= max(0.25 * abs(base_ate), 3.0 * sub_se)

    tests = [
        RefutationItem(
            test_name="Placebo Treatment Permutation",
            estimated_effect=round(base_ate, 4),
            refuted_effect=round(placebo_ate, 4),
            p_value=round(placebo_p, 4),
            passed=bool(placebo_passed),
            summary="Shuffled treatment collapses causal signal near zero.",
        ),
        RefutationItem(
            test_name="Random Common Cause Injection",
            estimated_effect=round(base_ate, 4),
            refuted_effect=round(rcc_ate, 4),
            p_value=round(rcc_p, 4),
            passed=bool(rcc_passed),
            summary="Adding random noise covariates leaves doubly-robust ATE stable.",
        ),
        RefutationItem(
            test_name="80% Data Subset Stability",
            estimated_effect=round(base_ate, 4),
            refuted_effect=round(sub_ate, 4),
            p_value=round(sub_p, 4),
            passed=bool(sub_passed),
            summary="Effect estimate holds consistently on random 80% subsample.",
        ),
    ]

    # Cinelli & Hazlett Omitted Variable Bias Robustness Value (partial R^2 bound)
    t_val = abs(base_ate) / max(1e-9, base_se)
    df_dof = max(10, len(y_arr) - x_arr.shape[1] - 2)
    f_q = float(t_val / np.sqrt(df_dof))
    rv_val = 0.5 * (np.sqrt((f_q**4) + 4.0 * (f_q**2)) - (f_q**2))
    t_crit = 1.96
    f_alpha = max(0.0, (abs(t_val) - t_crit) / np.sqrt(df_dof))
    rv_alpha = 0.5 * (np.sqrt((f_alpha**4) + 4.0 * (f_alpha**2)) - (f_alpha**2))
    max_pct = min(99.9, 100.0 * rv_val)

    interpretation = (
        f"An unobserved confounder would need to explain at least {max_pct:.1f}% "
        "of residual variance in BOTH treatment & outcome to drive causal effect to zero "
        f"(net ATE after cost = {net_ate:+.2f})."
    )
    sensitivity = SensitivitySummary(
        robustness_value_rv=round(float(rv_val), 4),
        robustness_value_alpha=round(float(rv_alpha), 4),
        max_confounding_before_flip_pct=round(float(max_pct), 2),
        interpretation=interpretation,
    )
    return RefutationSuiteResult(tests=tests, sensitivity=sensitivity)
