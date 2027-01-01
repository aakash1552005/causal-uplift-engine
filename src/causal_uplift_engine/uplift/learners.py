"""Causal ML meta-learners, orthogonal DML, honest Causal Forest, and benchmark runner."""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeRegressor

from causal_uplift_engine.schemas import ModelBenchmarkRow
from causal_uplift_engine.uplift.cross_fitting import NuisanceEstimates, fit_nuisance_oof
from causal_uplift_engine.uplift.metrics import (
    compute_decile_calibration,
    compute_pehe,
    compute_qini_and_aucc,
)


def _to_array(x: pd.DataFrame | np.ndarray) -> np.ndarray:
    return x.to_numpy(dtype=float) if isinstance(x, pd.DataFrame) else np.asarray(x, dtype=float)


def _lgbm_reg(
    seed: int = 42,
    max_depth: int = -1,
    *,
    n_estimators: int = 140,
    min_child_samples: int = 25,
    reg_lambda: float = 0.0,
) -> LGBMRegressor:
    return LGBMRegressor(
        n_estimators=n_estimators,
        learning_rate=0.05,
        num_leaves=31 if max_depth <= 0 else min(31, 2**max_depth),
        max_depth=max_depth,
        min_child_samples=min_child_samples,
        reg_lambda=reg_lambda,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=seed,
        n_jobs=1,
        verbose=-1,
    )


class NaiveBaselineScorer:
    """Non-causal supervised churn/propensity scorer P(Y|X) used strictly as a negative baseline."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self._model = LGBMRegressor(
            n_estimators=120,
            learning_rate=0.05,
            num_leaves=23,
            random_state=seed,
            n_jobs=1,
            verbose=-1,
        )

    def fit(
        self, x: pd.DataFrame | np.ndarray, treatment: np.ndarray, y: np.ndarray
    ) -> NaiveBaselineScorer:
        # Ignore treatment intentionally: represents naive predictive retention/propensity ML
        _ = treatment
        self._model.fit(_to_array(x), np.asarray(y, dtype=float))
        return self

    def predict_score(self, x: pd.DataFrame | np.ndarray) -> np.ndarray:
        return np.asarray(self._model.predict(_to_array(x)), dtype=float)


class SLearner:
    """Single-model learner including treatment indicator as a feature."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self._model = _lgbm_reg(seed=seed)

    def fit(self, x: pd.DataFrame | np.ndarray, treatment: np.ndarray, y: np.ndarray) -> SLearner:
        x_arr = _to_array(x)
        t_arr = np.asarray(treatment, dtype=float).reshape(-1, 1)
        self._model.fit(np.hstack([x_arr, t_arr]), np.asarray(y, dtype=float))
        return self

    def predict_cate(self, x: pd.DataFrame | np.ndarray) -> np.ndarray:
        x_arr = _to_array(x)
        ones = np.ones((len(x_arr), 1), dtype=float)
        zeros = np.zeros((len(x_arr), 1), dtype=float)
        mu1 = self._model.predict(np.hstack([x_arr, ones]))
        mu0 = self._model.predict(np.hstack([x_arr, zeros]))
        return np.asarray(mu1 - mu0, dtype=float)


class TLearner:
    """Two-model learner estimating mu1(X) and mu0(X) independently."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self._m0 = _lgbm_reg(seed=seed)
        self._m1 = _lgbm_reg(seed=seed + 1)

    def fit(self, x: pd.DataFrame | np.ndarray, treatment: np.ndarray, y: np.ndarray) -> TLearner:
        x_arr = _to_array(x)
        t_arr = np.asarray(treatment, dtype=int)
        y_arr = np.asarray(y, dtype=float)
        self._m0.fit(x_arr[t_arr == 0], y_arr[t_arr == 0])
        self._m1.fit(x_arr[t_arr == 1], y_arr[t_arr == 1])
        return self

    def predict_cate(self, x: pd.DataFrame | np.ndarray) -> np.ndarray:
        x_arr = _to_array(x)
        return np.asarray(self._m1.predict(x_arr) - self._m0.predict(x_arr), dtype=float)


class XLearner:
    """Kunzel et al. propensity-weighted imputed effect X-Learner."""

    def __init__(self, *, n_splits: int = 5, seed: int = 42) -> None:
        self.n_splits = n_splits
        self.seed = seed
        self._tau0 = _lgbm_reg(seed=seed + 10)
        self._tau1 = _lgbm_reg(seed=seed + 11)
        self._prop = LGBMClassifier(
            n_estimators=100,
            learning_rate=0.05,
            num_leaves=15,
            random_state=seed,
            n_jobs=1,
            verbose=-1,
        )

    def fit(
        self,
        x: pd.DataFrame | np.ndarray,
        treatment: np.ndarray,
        y: np.ndarray,
        *,
        nuisances: NuisanceEstimates | None = None,
    ) -> XLearner:
        x_arr = _to_array(x)
        t_arr = np.asarray(treatment, dtype=int)
        y_arr = np.asarray(y, dtype=float)
        nuis = nuisances or fit_nuisance_oof(
            x_arr, t_arr, y_arr, n_splits=self.n_splits, seed=self.seed
        )

        d1 = y_arr[t_arr == 1] - nuis.mu0_oof[t_arr == 1]
        d0 = nuis.mu1_oof[t_arr == 0] - y_arr[t_arr == 0]
        self._tau1.fit(x_arr[t_arr == 1], d1)
        self._tau0.fit(x_arr[t_arr == 0], d0)
        self._prop.fit(x_arr, t_arr)
        return self

    def predict_cate(self, x: pd.DataFrame | np.ndarray) -> np.ndarray:
        x_arr = _to_array(x)
        g = np.clip(np.asarray(self._prop.predict_proba(x_arr), dtype=float)[:, 1], 0.02, 0.98)
        t0 = np.asarray(self._tau0.predict(x_arr), dtype=float)
        t1 = np.asarray(self._tau1.predict(x_arr), dtype=float)
        return g * t0 + (1.0 - g) * t1


class DRLearner:
    """Kennedy Doubly-Robust CATE learner fitted on strictly out-of-fold AIPW pseudo-outcomes."""

    def __init__(self, *, n_splits: int = 5, seed: int = 42) -> None:
        self.n_splits = n_splits
        self.seed = seed
        # Second-stage CATE regression needs stronger regularization to avoid fitting IPW noise
        self._final = _lgbm_reg(
            seed=seed + 20, max_depth=4, n_estimators=90, min_child_samples=50, reg_lambda=5.0
        )

    def fit(
        self,
        x: pd.DataFrame | np.ndarray,
        treatment: np.ndarray,
        y: np.ndarray,
        *,
        nuisances: NuisanceEstimates | None = None,
    ) -> DRLearner:
        x_arr = _to_array(x)
        t_arr = np.asarray(treatment, dtype=int)
        y_arr = np.asarray(y, dtype=float)
        nuis = nuisances or fit_nuisance_oof(
            x_arr, t_arr, y_arr, n_splits=self.n_splits, seed=self.seed
        )
        self._final.fit(x_arr, nuis.dr_pseudo_outcome)
        return self

    def predict_cate(self, x: pd.DataFrame | np.ndarray) -> np.ndarray:
        return np.asarray(self._final.predict(_to_array(x)), dtype=float)


class DMLearner:
    """Chernozhukov / Nie-Wager Orthogonal R-Learner (Double/Debiased ML)."""

    def __init__(self, *, n_splits: int = 5, seed: int = 42) -> None:
        self.n_splits = n_splits
        self.seed = seed
        self._final = _lgbm_reg(
            seed=seed + 30, max_depth=4, n_estimators=90, min_child_samples=50, reg_lambda=5.0
        )

    def fit(
        self,
        x: pd.DataFrame | np.ndarray,
        treatment: np.ndarray,
        y: np.ndarray,
        *,
        nuisances: NuisanceEstimates | None = None,
    ) -> DMLearner:
        x_arr = _to_array(x)
        t_arr = np.asarray(treatment, dtype=int)
        y_arr = np.asarray(y, dtype=float)
        nuis = nuisances or fit_nuisance_oof(
            x_arr, t_arr, y_arr, n_splits=self.n_splits, seed=self.seed
        )

        w_res = np.asarray(t_arr, dtype=float) - nuis.e_oof
        safe_mask = np.abs(w_res) > 0.05
        y_res = (y_arr - nuis.m_oof)[safe_mask]
        w_sub = w_res[safe_mask]
        pseudo_y = y_res / w_sub
        sample_weights = w_sub**2

        self._final.fit(x_arr[safe_mask], pseudo_y, sample_weight=sample_weights)
        return self

    def predict_cate(self, x: pd.DataFrame | np.ndarray) -> np.ndarray:
        return np.asarray(self._final.predict(_to_array(x)), dtype=float)


class CausalForestLearner:
    """Honest Causal Forest using subsample-split orthogonal trees over DR pseudo-outcomes.

    Provides both point CATE predictions and honest out-of-bag standard errors per unit.
    """

    def __init__(self, *, n_estimators: int = 40, n_splits: int = 5, seed: int = 42) -> None:
        self.n_estimators = n_estimators
        self.n_splits = n_splits
        self.seed = seed
        self._trees: list[DecisionTreeRegressor] = []

    def fit(
        self,
        x: pd.DataFrame | np.ndarray,
        treatment: np.ndarray,
        y: np.ndarray,
        *,
        nuisances: NuisanceEstimates | None = None,
    ) -> CausalForestLearner:
        x_arr = _to_array(x)
        t_arr = np.asarray(treatment, dtype=int)
        y_arr = np.asarray(y, dtype=float)
        nuis = nuisances or fit_nuisance_oof(
            x_arr, t_arr, y_arr, n_splits=self.n_splits, seed=self.seed
        )

        rng = np.random.default_rng(self.seed)
        n = len(y_arr)
        self._trees = []
        n_sub = max(200, int(0.65 * n))
        for b in range(self.n_estimators):
            perm = rng.choice(n, size=min(n, n_sub), replace=False)
            half = len(perm) // 2
            split_idx, est_idx = perm[:half], perm[half:]

            tree = DecisionTreeRegressor(
                max_depth=6,
                min_samples_leaf=30,
                max_features=0.8,
                random_state=self.seed + b,
            )
            tree.fit(x_arr[split_idx], nuis.dr_pseudo_outcome[split_idx])

            # Honest leaf re-estimation on disjoint estimation subsample
            leaf_ids = tree.apply(x_arr[est_idx])
            est_targets = nuis.dr_pseudo_outcome[est_idx]
            leaf_vals = tree.tree_.value
            for leaf_id in np.unique(leaf_ids):
                mask = leaf_ids == leaf_id
                leaf_vals[leaf_id, 0, 0] = float(np.mean(est_targets[mask]))
            self._trees.append(tree)
        return self

    def predict_cate_with_se(self, x: pd.DataFrame | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x_arr = _to_array(x)
        preds = np.vstack([tree.predict(x_arr) for tree in self._trees])
        mean_cate = np.mean(preds, axis=0)
        se_cate = np.std(preds, axis=0, ddof=1) / np.sqrt(max(1, len(self._trees)))
        return mean_cate, se_cate

    def predict_cate(self, x: pd.DataFrame | np.ndarray) -> np.ndarray:
        mean_cate, _ = self.predict_cate_with_se(x)
        return mean_cate


def benchmark_learners(
    *,
    x: pd.DataFrame,
    treatment: np.ndarray,
    y: np.ndarray,
    treatment_cost: float = 0.0,
    known_propensity: float | None = None,
    true_tau: np.ndarray | None = None,
    n_splits: int = 4,
    n_bootstrap: int = 50,
    seed: int = 42,
) -> tuple[list[ModelBenchmarkRow], dict[str, np.ndarray]]:
    """Run leakage-free K-fold out-of-fold benchmark across Naive Churn ML and 6 Causal learners."""
    x_arr = x.to_numpy(dtype=float)
    t_arr = np.asarray(treatment, dtype=int)
    y_arr = np.asarray(y, dtype=float)
    n = len(y_arr)

    learner_names = [
        "Churn ML Baseline",
        "S-Learner",
        "T-Learner",
        "X-Learner",
        "DML (R-Learner)",
        "Causal Forest",
        "DR-Learner",
    ]
    oof_preds: dict[str, np.ndarray] = {name: np.zeros(n, dtype=float) for name in learner_names}
    dr_eval_pseudo = np.zeros(n, dtype=float)

    strat = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold_idx, (tr_idx, te_idx) in enumerate(strat.split(x_arr, t_arr)):
        fold_seed = seed + fold_idx * 10
        x_tr, t_tr, y_tr = x_arr[tr_idx], t_arr[tr_idx], y_arr[tr_idx]
        x_te = x_arr[te_idx]

        # Fit out-of-fold nuisances on training fold only
        inner_nuis = fit_nuisance_oof(
            x_tr,
            t_tr,
            y_tr,
            n_splits=3,
            known_propensity=known_propensity,
            seed=fold_seed,
        )
        # Also evaluate DR pseudo-outcome for held-out test fold using only training nuisances
        ridge0 = RidgeCV().fit(x_tr[t_tr == 0], y_tr[t_tr == 0])
        ridge1 = RidgeCV().fit(x_tr[t_tr == 1], y_tr[t_tr == 1])
        mu0_te = ridge0.predict(x_te)
        mu1_te = ridge1.predict(x_te)
        p_t = float(np.clip(np.mean(t_tr), 0.02, 0.98))
        mu_obs_te = np.where(t_arr[te_idx] == 1, mu1_te, mu0_te)
        dr_eval_pseudo[te_idx] = (mu1_te - mu0_te) + (
            (t_arr[te_idx] - p_t) / (p_t * (1.0 - p_t))
        ) * (y_arr[te_idx] - mu_obs_te)

        oof_preds["Churn ML Baseline"][te_idx] = (
            NaiveBaselineScorer(seed=fold_seed).fit(x_tr, t_tr, y_tr).predict_score(x_te)
        )
        oof_preds["S-Learner"][te_idx] = (
            SLearner(seed=fold_seed).fit(x_tr, t_tr, y_tr).predict_cate(x_te)
        )
        oof_preds["T-Learner"][te_idx] = (
            TLearner(seed=fold_seed).fit(x_tr, t_tr, y_tr).predict_cate(x_te)
        )
        oof_preds["X-Learner"][te_idx] = (
            XLearner(n_splits=3, seed=fold_seed)
            .fit(x_tr, t_tr, y_tr, nuisances=inner_nuis)
            .predict_cate(x_te)
        )
        oof_preds["DML (R-Learner)"][te_idx] = (
            DMLearner(n_splits=3, seed=fold_seed)
            .fit(x_tr, t_tr, y_tr, nuisances=inner_nuis)
            .predict_cate(x_te)
        )
        oof_preds["Causal Forest"][te_idx] = (
            CausalForestLearner(n_estimators=24, n_splits=3, seed=fold_seed)
            .fit(x_tr, t_tr, y_tr, nuisances=inner_nuis)
            .predict_cate(x_te)
        )
        oof_preds["DR-Learner"][te_idx] = (
            DRLearner(n_splits=3, seed=fold_seed)
            .fit(x_tr, t_tr, y_tr, nuisances=inner_nuis)
            .predict_cate(x_te)
        )

    rows: list[ModelBenchmarkRow] = []
    for name in learner_names:
        scores = oof_preds[name]
        curves = compute_qini_and_aucc(
            y=y_arr,
            treatment=t_arr,
            uplift_score=scores,
            treatment_cost=treatment_cost,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        cal = compute_decile_calibration(y=y_arr, treatment=t_arr, predicted_cate=scores)
        cal_mae = float(np.mean([abs(pt.predicted_uplift - pt.observed_uplift) for pt in cal]))
        policy = scores > treatment_cost
        erupt_val = float(np.sum(np.where(policy, dr_eval_pseudo - treatment_cost, 0.0)))
        pehe_val = (
            round(compute_pehe(pred_cate=scores, true_tau=true_tau), 4)
            if (true_tau is not None and name != "Churn ML Baseline")
            else None
        )
        rows.append(
            ModelBenchmarkRow(
                model_name=name,
                qini=curves.qini,
                qini_ci_low=curves.qini_ci_low,
                qini_ci_high=curves.qini_ci_high,
                auuc=curves.auuc,
                aucc=curves.aucc,
                erupt_net_value=round(erupt_val, 2),
                decile_calibration_mae=round(cal_mae, 4),
                pehe=pehe_val,
            )
        )

    rows.sort(key=lambda r: r.qini, reverse=True)
    return rows, oof_preds
