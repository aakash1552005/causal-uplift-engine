"""Covariate balance (SMD), propensity overlap, trimming, and Effective Sample Size audit."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from causal_uplift_engine.schemas import BalanceReport, CovariateBalanceItem, PropensityBin


def audit_covariate_balance(
    df: pd.DataFrame,
    *,
    feature_cols: Sequence[str],
    treatment_col: str = "treatment",
    smd_threshold: float = 0.10,
    trim_eps: float = 0.05,
) -> BalanceReport:
    """Compute Standardized Mean Differences (SMD), overlap, and IPW ESS ratio."""
    t = df[treatment_col].to_numpy(dtype=int)
    ctrl_mask = t == 0
    trt_mask = t == 1
    if not ctrl_mask.any() or not trt_mask.any():
        raise ValueError("Both control (0) and treated (1) rows are required for balance audit.")

    numeric_cols = [c for c in feature_cols if c in df.columns]
    items: list[CovariateBalanceItem] = []
    for col in numeric_cols:
        vals = df[col].to_numpy(dtype=float)
        x0 = vals[ctrl_mask]
        x1 = vals[trt_mask]
        m0, m1 = float(np.mean(x0)), float(np.mean(x1))
        pooled_sd = float(np.sqrt(0.5 * (np.var(x0, ddof=1) + np.var(x1, ddof=1))))
        smd = (m1 - m0) / pooled_sd if pooled_sd > 1e-12 else 0.0
        items.append(
            CovariateBalanceItem(
                feature=col,
                mean_control=round(m0, 4),
                mean_treated=round(m1, 4),
                smd=round(smd, 4),
                abs_smd=round(abs(smd), 4),
            )
        )

    items.sort(key=lambda item: item.abs_smd, reverse=True)
    max_abs_smd = max((item.abs_smd for item in items), default=0.0)
    mean_abs_smd = float(np.mean([item.abs_smd for item in items])) if items else 0.0

    # Propensity overlap & Kish Effective Sample Size ratio under stabilized IPW weights
    x_mat = df[numeric_cols].to_numpy(dtype=float)
    x_scaled = StandardScaler().fit_transform(x_mat)
    clf = LogisticRegression(max_iter=500, random_state=42)
    clf.fit(x_scaled, t)
    e_hat = clf.predict_proba(x_scaled)[:, 1].clip(1e-4, 1.0 - 1e-4)

    p_t = float(np.mean(t))
    ipw = np.where(t == 1, p_t / e_hat, (1.0 - p_t) / (1.0 - e_hat))
    ess = float((np.sum(ipw) ** 2) / np.sum(ipw**2))
    ess_ratio = min(1.0, ess / len(df))

    overlap_mask = (e_hat >= trim_eps) & (e_hat <= 1.0 - trim_eps)
    overlap_retained_pct = 100.0 * float(np.mean(overlap_mask))

    edges = np.linspace(0.0, 1.0, 11)
    ctrl_hist, _ = np.histogram(e_hat[ctrl_mask], bins=edges)
    trt_hist, _ = np.histogram(e_hat[trt_mask], bins=edges)
    n_c = max(1, int(ctrl_mask.sum()))
    n_t = max(1, int(trt_mask.sum()))
    propensity_bins = [
        PropensityBin(
            bin_label=f"{edges[i]:.1f}–{edges[i + 1]:.1f}",
            midpoint=round(float(0.5 * (edges[i] + edges[i + 1])), 2),
            control_pct=round(100.0 * float(ctrl_hist[i]) / n_c, 2),
            treated_pct=round(100.0 * float(trt_hist[i]) / n_t, 2),
        )
        for i in range(len(edges) - 1)
    ]

    return BalanceReport(
        balanced=bool(max_abs_smd < smd_threshold),
        max_abs_smd=round(max_abs_smd, 4),
        mean_abs_smd=round(mean_abs_smd, 4),
        ess_ratio=round(ess_ratio, 4),
        overlap_retained_pct=round(overlap_retained_pct, 2),
        items=items,
        propensity_bins=propensity_bins,
    )
