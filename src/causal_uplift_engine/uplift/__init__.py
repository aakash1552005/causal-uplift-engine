"""Causal uplift estimation, cross-fitting, policy optimization, and refutation."""

from causal_uplift_engine.uplift.cross_fitting import NuisanceEstimates, fit_nuisance_oof
from causal_uplift_engine.uplift.learners import (
    CausalForestLearner,
    DMLearner,
    DRLearner,
    NaiveBaselineScorer,
    SLearner,
    TLearner,
    XLearner,
    benchmark_learners,
)
from causal_uplift_engine.uplift.metrics import (
    UpliftCurveSummary,
    compute_decile_calibration,
    compute_pehe,
    compute_qini_and_aucc,
)
from causal_uplift_engine.uplift.policy import (
    EruptPolicyValue,
    distill_policy_tree,
    estimate_erupt_policy_value,
    simulate_budget_grid,
    solve_multi_arm_budget_allocation,
)
from causal_uplift_engine.uplift.refutation import RefutationSuiteResult, run_refutation_suite

__all__ = [
    "CausalForestLearner",
    "DMLearner",
    "DRLearner",
    "EruptPolicyValue",
    "NaiveBaselineScorer",
    "NuisanceEstimates",
    "RefutationSuiteResult",
    "SLearner",
    "TLearner",
    "UpliftCurveSummary",
    "XLearner",
    "benchmark_learners",
    "compute_decile_calibration",
    "compute_pehe",
    "compute_qini_and_aucc",
    "distill_policy_tree",
    "estimate_erupt_policy_value",
    "fit_nuisance_oof",
    "run_refutation_suite",
    "simulate_budget_grid",
    "solve_multi_arm_budget_allocation",
]
