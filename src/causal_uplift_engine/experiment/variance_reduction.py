"""CUPED & Cross-Fitted CUPAC variance reduction engines."""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.stats import t as student_t
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from causal_uplift_engine.schemas import VarianceAdjustedEstimate


def _welch_ate_summary(
    y: np.ndarray,
    treatment: np.ndarray,
    *,
    method: str,
    raw_se: float | None = None,
    alpha: float = 0.05,
) -> VarianceAdjustedEstimate:
    t = np.asarray(treatment, dtype=int)
    vals = np.asarray(y, dtype=float)
    y0 = vals[t == 0]
    y1 = vals[t == 1]
    if len(y0) < 2 or len(y1) < 2:
        raise ValueError("Need at least 2 samples in both control and treatment arms.")

    v0 = float(np.var(y0, ddof=1)) / len(y0)
    v1 = float(np.var(y1, ddof=1)) / len(y1)
    se = float(np.sqrt(v0 + v1))
    ate = float(np.mean(y1) - np.mean(y0))

    if se <= 1e-12:
        p_val = 1.0
        crit = 1.96
    else:
        t_stat = ate / se
        denom = (v0**2) / (len(y0) - 1) + (v1**2) / (len(y1) - 1)
        df = ((v0 + v1) ** 2) / denom if denom > 0 else len(vals) - 2
        p_val = float(2.0 * student_t.sf(abs(t_stat), df=df))
        crit = float(student_t.ppf(1.0 - alpha / 2.0, df=df))

    base_se = raw_se if raw_se is not None else se
    var_red_pct = max(0.0, 100.0 * (1.0 - (se**2) / (base_se**2))) if base_se > 1e-12 else 0.0

    return VarianceAdjustedEstimate(
        method=method,
        ate=round(ate, 6),
        se=round(se, 6),
        ci_low=round(ate - crit * se, 6),
        ci_high=round(ate + crit * se, 6),
        p_value=float(p_val),
        raw_se=round(base_se, 6),
        variance_reduction_pct=round(var_red_pct, 2),
        sample_size_savings_pct=round(var_red_pct, 2),
        significant=bool(p_val < alpha),
    )


def run_raw_ab(
    y: np.ndarray | pd.Series,
    treatment: np.ndarray | pd.Series,
    *,
    alpha: float = 0.05,
) -> VarianceAdjustedEstimate:
    """Standard unadjusted Welch two-sample ATE estimate."""
    return _welch_ate_summary(
        np.asarray(y, dtype=float), np.asarray(treatment), method="raw", alpha=alpha
    )


def run_cuped(
    y: np.ndarray | pd.Series,
    treatment: np.ndarray | pd.Series,
    pre_covariate: np.ndarray | pd.Series,
    *,
    alpha: float = 0.05,
) -> VarianceAdjustedEstimate:
    """CUPED variance reduction using pooled pre-experiment covariate."""
    y_arr = np.asarray(y, dtype=float)
    t_arr = np.asarray(treatment, dtype=int)
    x_arr = np.asarray(pre_covariate, dtype=float)

    raw_est = _welch_ate_summary(y_arr, t_arr, method="raw", alpha=alpha)
    var_x = float(np.var(x_arr, ddof=1))
    if var_x <= 1e-12:
        return raw_est.model_copy(update={"method": "cuped"})

    cov_xy = float(np.cov(y_arr, x_arr, ddof=1)[0, 1])
    theta = cov_xy / var_x
    y_adj = y_arr - theta * (x_arr - float(np.mean(x_arr)))
    return _welch_ate_summary(y_adj, t_arr, method="cuped", raw_se=raw_est.se, alpha=alpha)


def run_cupac(
    y: np.ndarray | pd.Series,
    treatment: np.ndarray | pd.Series,
    pre_features: pd.DataFrame | np.ndarray,
    *,
    n_splits: int = 5,
    alpha: float = 0.05,
    seed: int = 42,
) -> VarianceAdjustedEstimate:
    """CUPAC: Cross-fitted ML prediction of pre-experiment covariates as CUPED control variate.

    Out-of-fold cross-fitting guarantees zero target leakage into finite-sample variance
    reduction and preserves unbiased Type-I error on A/A null tests.
    """
    y_arr = np.asarray(y, dtype=float)
    t_arr = np.asarray(treatment, dtype=int)
    x_mat = (
        pre_features.to_numpy(dtype=float)
        if isinstance(pre_features, pd.DataFrame)
        else np.asarray(pre_features, dtype=float)
    )
    if x_mat.ndim == 1:
        x_mat = x_mat.reshape(-1, 1)

    raw_est = _welch_ate_summary(y_arr, t_arr, method="raw", alpha=alpha)
    n = len(y_arr)
    oof_pred = np.zeros(n, dtype=float)
    kf = KFold(n_splits=min(n_splits, max(2, n // 10)), shuffle=True, random_state=seed)

    for train_idx, test_idx in kf.split(x_mat):
        x_tr, y_tr = x_mat[train_idx], y_arr[train_idx]
        x_te = x_mat[test_idx]

        # Blend LightGBM + scaled Ridge to capture both smooth linear and nonlinear pre-signal
        scaler = StandardScaler()
        ridge = RidgeCV(alphas=np.logspace(-2, 3, 12))
        ridge.fit(scaler.fit_transform(x_tr), y_tr)
        pred_ridge = ridge.predict(scaler.transform(x_te))

        if len(x_tr) >= 120:
            gbm = LGBMRegressor(
                n_estimators=120,
                learning_rate=0.05,
                num_leaves=31,
                min_child_samples=20,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=seed,
                verbose=-1,
            )
            gbm.fit(x_tr, y_tr)
            oof_pred[test_idx] = 0.75 * gbm.predict(x_te) + 0.25 * pred_ridge
        else:
            oof_pred[test_idx] = pred_ridge

    var_c = float(np.var(oof_pred, ddof=1))
    if var_c <= 1e-12:
        return raw_est.model_copy(update={"method": "cupac"})

    cov_yc = float(np.cov(y_arr, oof_pred, ddof=1)[0, 1])
    theta = cov_yc / var_c
    y_adj = y_arr - theta * (oof_pred - float(np.mean(oof_pred)))
    return _welch_ate_summary(y_adj, t_arr, method="cupac", raw_se=raw_est.se, alpha=alpha)
