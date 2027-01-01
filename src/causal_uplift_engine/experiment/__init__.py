"""Experimentation integrity, variance reduction, and sequential inference modules."""

from causal_uplift_engine.experiment.analyzer import analyze_experiment
from causal_uplift_engine.experiment.balance import audit_covariate_balance
from causal_uplift_engine.experiment.sequential import (
    compute_required_sample_size,
    run_msprt,
    run_sequential_trajectory,
)
from causal_uplift_engine.experiment.srm import detect_srm
from causal_uplift_engine.experiment.variance_reduction import run_cupac, run_cuped

__all__ = [
    "analyze_experiment",
    "audit_covariate_balance",
    "compute_required_sample_size",
    "detect_srm",
    "run_cupac",
    "run_cuped",
    "run_msprt",
    "run_sequential_trajectory",
]
