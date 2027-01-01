"""Leakage-proof K-fold cross-fitting engine for nuisance models and AIPW pseudo-outcomes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import StratifiedKFold


@dataclass(frozen=True)
class NuisanceEstimates:
    mu0_oof: np.ndarray
    mu1_oof: np.ndarray
    m_oof: np.ndarray
    e_oof: np.ndarray
    dr_pseudo_outcome: np.ndarray


def _make_regressor(
    *, seed: int, fast: bool = False
) -> LGBMRegressor | HistGradientBoostingRegressor:
    if fast:
        return HistGradientBoostingRegressor(
            max_iter=80,
            max_depth=5,
            learning_rate=0.06,
            min_samples_leaf=25,
            random_state=seed,
        )
    return LGBMRegressor(
        n_estimators=160,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=25,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=seed,
        n_jobs=1,
        verbose=-1,
    )


def _make_classifier(*, seed: int, fast: bool = False):
    if fast:
        return HistGradientBoostingClassifier(
            max_iter=80,
            max_depth=5,
            learning_rate=0.06,
            min_samples_leaf=25,
            random_state=seed,
        )
    return LGBMClassifier(
        n_estimators=120,
        learning_rate=0.05,
        num_leaves=23,
        min_child_samples=30,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=seed,
        n_jobs=1,
        verbose=-1,
    )


def fit_nuisance_oof(
    x: pd.DataFrame | np.ndarray,
    treatment: np.ndarray,
    y: np.ndarray,
    *,
    n_splits: int = 5,
    propensity_clip: float = 0.02,
    known_propensity: float | None = None,
    seed: int = 42,
) -> NuisanceEstimates:
    """Estimate mu0(X), mu1(X), m(X), and e(X) out-of-fold, returning DR pseudo-outcomes."""
    x_arr = x.to_numpy(dtype=float) if isinstance(x, pd.DataFrame) else np.asarray(x, dtype=float)
    t_arr = np.asarray(treatment, dtype=int)
    y_arr = np.asarray(y, dtype=float)

    n = len(y_arr)
    mu0_oof = np.zeros(n, dtype=float)
    mu1_oof = np.zeros(n, dtype=float)
    m_oof = np.zeros(n, dtype=float)
    e_oof = np.zeros(n, dtype=float)

    strat = StratifiedKFold(n_splits=max(2, n_splits), shuffle=True, random_state=seed)
    for fold_idx, (tr_idx, te_idx) in enumerate(strat.split(x_arr, t_arr)):
        fold_seed = seed + fold_idx
        x_tr, t_tr, y_tr = x_arr[tr_idx], t_arr[tr_idx], y_arr[tr_idx]
        x_te = x_arr[te_idx]

        # Outcome models on treated vs control inside training fold only
        ctrl_mask = t_tr == 0
        trt_mask = t_tr == 1

        mod0 = _make_regressor(seed=fold_seed)
        mod0.fit(x_tr[ctrl_mask], y_tr[ctrl_mask])
        mu0_oof[te_idx] = mod0.predict(x_te)

        mod1 = _make_regressor(seed=fold_seed + 100)
        mod1.fit(x_tr[trt_mask], y_tr[trt_mask])
        mu1_oof[te_idx] = mod1.predict(x_te)

        mod_m = _make_regressor(seed=fold_seed + 200)
        mod_m.fit(x_tr, y_tr)
        m_oof[te_idx] = mod_m.predict(x_te)

        if known_propensity is not None:
            e_oof[te_idx] = float(np.clip(known_propensity, propensity_clip, 1.0 - propensity_clip))
        else:
            prop_mod = _make_classifier(seed=fold_seed + 300)
            prop_mod.fit(x_tr, t_tr)
            e_oof[te_idx] = np.clip(
                np.asarray(prop_mod.predict_proba(x_te), dtype=float)[:, 1],
                propensity_clip,
                1.0 - propensity_clip,
            )

    mu_observed = np.where(t_arr == 1, mu1_oof, mu0_oof)
    weights = (t_arr - e_oof) / (e_oof * (1.0 - e_oof))
    dr_pseudo = (mu1_oof - mu0_oof) + weights * (y_arr - mu_observed)

    return NuisanceEstimates(
        mu0_oof=mu0_oof,
        mu1_oof=mu1_oof,
        m_oof=m_oof,
        e_oof=e_oof,
        dr_pseudo_outcome=dr_pseudo,
    )
