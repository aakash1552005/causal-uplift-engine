"""Uplift evaluation curves (Qini, AUUC, Cost-Aware AUCC), calibration, bootstrap CIs, PEHE."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from causal_uplift_engine.schemas import DecilePoint


@dataclass(frozen=True)
class UpliftCurveSummary:
    qini: float
    qini_ci_low: float
    qini_ci_high: float
    auuc: float
    aucc: float


def _cumulative_uplift_series(
    y: np.ndarray,
    treatment: np.ndarray,
    score: np.ndarray,
    treatment_cost: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute cumulative empirical uplift & net-profit series sorted by descending score."""
    order = np.argsort(-score, kind="mergesort")
    y_ord = y[order]
    t_ord = treatment[order]

    n_t = np.cumsum(t_ord)
    n_c = np.cumsum(1 - t_ord)
    y_t = np.cumsum(y_ord * t_ord)
    y_c = np.cumsum(y_ord * (1 - t_ord))

    with np.errstate(divide="ignore", invalid="ignore"):
        rate_t = np.where(n_t > 0, y_t / n_t, 0.0)
        rate_c = np.where(n_c > 0, y_c / n_c, 0.0)
    k = np.arange(1, len(y) + 1, dtype=float)
    # Total incremental gain if top k fraction is treated vs untreated baseline
    uplift_gains = (rate_t - rate_c) * k
    # Radcliffe Qini incremental gain scaling by cumulative treated vs scaled control
    with np.errstate(divide="ignore", invalid="ignore"):
        qini_curve = np.where(n_c > 0, y_t - y_c * (n_t / n_c), 0.0)
    net_profit_curve = uplift_gains - treatment_cost * k
    return uplift_gains, qini_curve, net_profit_curve


def compute_qini_and_aucc(
    *,
    y: np.ndarray,
    treatment: np.ndarray,
    uplift_score: np.ndarray,
    treatment_cost: float = 0.0,
    n_bootstrap: int = 50,
    seed: int = 42,
) -> UpliftCurveSummary:
    """Compute normalized Qini coefficient, AUUC, Cost-Aware AUCC, and paired bootstrap CI."""
    y_arr = np.asarray(y, dtype=float)
    t_arr = np.asarray(treatment, dtype=int)
    s_arr = np.asarray(uplift_score, dtype=float)
    n = len(y_arr)
    if n < 10:
        raise ValueError("Need at least 10 samples to compute uplift curves.")

    def _point_metrics(
        yy: np.ndarray, tt: np.ndarray, ss: np.ndarray
    ) -> tuple[float, float, float]:
        uplift_gains, qini_curve, net_curve = _cumulative_uplift_series(
            yy, tt, ss, treatment_cost=treatment_cost
        )
        m = len(yy)
        # Random baseline area for Qini and AUUC
        random_qini_end = float(qini_curve[-1])
        random_qini_area = 0.5 * random_qini_end * m
        qini_raw_area = float(np.trapezoid(np.r_[0.0, qini_curve])) - random_qini_area
        total_trt = max(1, int(tt.sum()))
        scale = float(total_trt * m)
        norm_qini = qini_raw_area / scale

        auuc_norm = float(np.trapezoid(np.r_[0.0, uplift_gains])) / (m * m)
        aucc_norm = float(np.trapezoid(np.r_[0.0, net_curve])) / (m * m)
        return norm_qini, auuc_norm, aucc_norm

    qini, auuc, aucc = _point_metrics(y_arr, t_arr, s_arr)

    rng = np.random.default_rng(seed)
    boot_qinis: list[float] = []
    for _ in range(max(10, n_bootstrap)):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(t_arr[idx])) < 2:
            continue
        q_b, _, _ = _point_metrics(y_arr[idx], t_arr[idx], s_arr[idx])
        boot_qinis.append(q_b)

    ci_low = float(np.percentile(boot_qinis, 2.5)) if boot_qinis else qini
    ci_high = float(np.percentile(boot_qinis, 97.5)) if boot_qinis else qini

    return UpliftCurveSummary(
        qini=round(qini, 6),
        qini_ci_low=round(ci_low, 6),
        qini_ci_high=round(ci_high, 6),
        auuc=round(auuc, 6),
        aucc=round(aucc, 6),
    )


def compute_decile_calibration(
    *,
    y: np.ndarray,
    treatment: np.ndarray,
    predicted_cate: np.ndarray,
    n_bins: int = 10,
) -> list[DecilePoint]:
    """Compare predicted mean CATE vs empirical subgroup ATE across sorted uplift deciles."""
    y_arr = np.asarray(y, dtype=float)
    t_arr = np.asarray(treatment, dtype=int)
    p_arr = np.asarray(predicted_cate, dtype=float)

    order = np.argsort(-p_arr, kind="mergesort")
    chunks = np.array_split(order, n_bins)
    points: list[DecilePoint] = []
    for idx_bin, chunk in enumerate(chunks, start=1):
        sub_y = y_arr[chunk]
        sub_t = t_arr[chunk]
        sub_p = p_arr[chunk]
        y1 = sub_y[sub_t == 1]
        y0 = sub_y[sub_t == 0]
        obs_uplift = float(np.mean(y1) - np.mean(y0)) if (len(y1) > 0 and len(y0) > 0) else 0.0
        points.append(
            DecilePoint(
                decile=idx_bin,
                label=f"D{idx_bin}",
                predicted_uplift=round(float(np.mean(sub_p)), 5),
                observed_uplift=round(obs_uplift, 5),
                count=len(chunk),
            )
        )
    return points


def compute_pehe(*, pred_cate: np.ndarray, true_tau: np.ndarray) -> float:
    """Precision in Estimation of Heterogeneous Effect (RMSE vs known ground-truth ITE)."""
    diff = np.asarray(pred_cate, dtype=float) - np.asarray(true_tau, dtype=float)
    return float(np.sqrt(np.mean(diff**2)))
