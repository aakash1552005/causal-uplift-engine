"""Synthetic causal Data Generating Process (DGP) with known ground-truth ITE."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -25.0, 25.0)))


def generate_causal_dataset(
    n: int = 10000,
    *,
    confounded: bool = False,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a realistic retention/promo dataset with known individual causal uplift.

    Produces all four causal quadrants:
      - persuadable: positive incremental lift from outreach/coupon
      - sure_thing: converts anyway (~78% baseline, ~0% lift)
      - lost_cause: neither converts nor responds (~8% baseline, ~0% lift)
      - sleeping_dog: negatively reacts to outreach (high churn / unsubscribe backlash)
    """
    rng = np.random.default_rng(seed)

    recency_days = rng.gamma(shape=2.4, scale=18.0, size=n).clip(1.0, 180.0)
    history_spend = np.exp(rng.normal(4.8, 0.75, size=n)).clip(10.0, 1500.0)
    engagement_score = rng.beta(2.2, 2.5, size=n)
    tenure_months = rng.integers(1, 61, size=n).astype(float)
    channel = rng.choice(["email", "mobile", "web"], size=n, p=[0.45, 0.35, 0.20])
    platform = rng.choice(["android", "web", "ios_safari"], size=n, p=[0.42, 0.38, 0.20])

    # Pre-experiment outcome strongly correlated with future baseline behavior (for CUPED/CUPAC)
    pre_signal = (
        0.9 * np.log1p(history_spend)
        + 1.8 * engagement_score
        - 0.015 * recency_days
        + 0.35 * np.tanh((tenure_months - 18.0) / 12.0)
    )
    pre_outcome = np.maximum(
        0.0,
        8.0 * pre_signal + rng.normal(0.0, 4.5, size=n),
    )

    # Assign explicit realistic quadrant structure tied to observable features + noise
    quadrant = np.full(n, "lost_cause", dtype=object)
    is_sleeping_dog = (engagement_score < 0.24) & (tenure_months >= 24.0)
    is_sure_thing = (~is_sleeping_dog) & (engagement_score >= 0.68) & (recency_days <= 40.0)
    is_persuadable = (
        (~is_sleeping_dog) & (~is_sure_thing) & (recency_days <= 85.0) & (history_spend >= 75.0)
    )
    quadrant[is_sleeping_dog] = "sleeping_dog"
    quadrant[is_sure_thing] = "sure_thing"
    quadrant[is_persuadable] = "persuadable"

    # Ground-truth probability uplift tau(X)
    true_tau = np.zeros(n, dtype=float)
    true_tau[is_persuadable] = (
        0.16
        + 0.14 * np.exp(-recency_days[is_persuadable] / 45.0)
        + 0.08 * engagement_score[is_persuadable]
    )
    true_tau[is_sure_thing] = rng.normal(0.005, 0.01, size=int(is_sure_thing.sum()))
    true_tau[quadrant == "lost_cause"] = rng.normal(
        0.002, 0.008, size=int((quadrant == "lost_cause").sum())
    )
    true_tau[is_sleeping_dog] = -0.20 - 0.12 * (tenure_months[is_sleeping_dog] / 60.0)

    # Baseline potential conversion probability mu0(X)
    p0 = np.full(n, 0.08, dtype=float)
    p0[is_persuadable] = _sigmoid(
        -1.35 + 0.002 * history_spend[is_persuadable] - 0.012 * recency_days[is_persuadable]
    )
    p0[is_sure_thing] = _sigmoid(1.25 + 0.6 * engagement_score[is_sure_thing])
    p0[quadrant == "lost_cause"] = _sigmoid(-2.3 + 0.3 * engagement_score[quadrant == "lost_cause"])
    p0[is_sleeping_dog] = _sigmoid(0.85 - 0.005 * recency_days[is_sleeping_dog])

    p1 = np.clip(p0 + true_tau, 0.01, 0.99)
    true_tau = p1 - p0

    if confounded:
        logits = (
            -0.3
            + 0.004 * (history_spend - history_spend.mean())
            + 1.6 * (engagement_score - 0.5)
            - 0.015 * (recency_days - 40.0)
        )
        propensity = _sigmoid(logits).clip(0.12, 0.88)
    else:
        propensity = np.full(n, 0.5, dtype=float)

    treatment = rng.binomial(1, propensity, size=n).astype(int)
    conv_prob = np.where(treatment == 1, p1, p0)
    outcome = rng.binomial(1, conv_prob, size=n).astype(int)

    # Order value conditioned on conversion + pre-experiment baseline spend correlation
    order_value = (
        18.0 + 0.14 * history_spend + 0.45 * pre_outcome + rng.gamma(2.0, 6.0, size=n)
    ).clip(15.0, 350.0)
    revenue = np.where(outcome == 1, order_value, 0.0)

    # True individual revenue uplift E[R(1) - R(0) | X] for evaluation
    expected_value = 18.0 + 0.14 * history_spend + 0.45 * pre_outcome + 12.0
    true_revenue_tau = true_tau * expected_value

    return pd.DataFrame(
        {
            "recency_days": np.round(recency_days, 2),
            "history_spend": np.round(history_spend, 2),
            "engagement_score": np.round(engagement_score, 4),
            "tenure_months": tenure_months,
            "channel": channel,
            "platform": platform,
            "pre_outcome": np.round(pre_outcome, 3),
            "propensity": np.round(propensity, 4),
            "treatment": treatment,
            "outcome": outcome,
            "revenue": np.round(revenue, 2),
            "true_tau": np.round(true_tau, 5),
            "true_revenue_tau": np.round(true_revenue_tau, 3),
            "quadrant": quadrant,
        }
    )
