"""Pydantic v2 schemas for experimentation diagnostics, uplift evaluation, and policy ROI."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class SrmSliceResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    column: str
    segment_value: str
    observed_counts: dict[str, int]
    expected_ratios: dict[str, float]
    chi2_stat: float
    p_value: float
    adjusted_p_value: float
    passed: bool


class SrmReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    passed: bool
    chi2_stat: float
    p_value: float
    total_samples: int
    observed_counts: dict[str, int]
    expected_counts: dict[str, float]
    observed_ratios: dict[str, float]
    expected_ratios: dict[str, float]
    failing_slices: list[SrmSliceResult] = Field(default_factory=list)


class CovariateBalanceItem(BaseModel):
    model_config = ConfigDict(frozen=True)

    feature: str
    mean_control: float
    mean_treated: float
    smd: float
    abs_smd: float


class PropensityBin(BaseModel):
    model_config = ConfigDict(frozen=True)

    bin_label: str
    midpoint: float
    control_pct: float
    treated_pct: float


class BalanceReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    balanced: bool
    max_abs_smd: float
    mean_abs_smd: float
    ess_ratio: float
    overlap_retained_pct: float
    items: list[CovariateBalanceItem]
    propensity_bins: list[PropensityBin] = Field(default_factory=list)


class VarianceAdjustedEstimate(BaseModel):
    model_config = ConfigDict(frozen=True)

    method: str
    ate: float
    se: float
    ci_low: float
    ci_high: float
    p_value: float
    raw_se: float
    variance_reduction_pct: float
    sample_size_savings_pct: float
    significant: bool


class SequentialResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    n_total: int
    n_control: int
    n_treated: int
    ate: float
    se: float
    naive_p_value: float
    naive_significant: bool
    msprt_lambda: float
    always_valid_p_value: float
    ci_low: float
    ci_high: float
    significant: bool


class SequentialPoint(BaseModel):
    model_config = ConfigDict(frozen=True)

    step_n: int
    ate: float
    naive_p_value: float
    naive_significant: bool
    msprt_lambda: float
    always_valid_p_value: float
    msprt_significant: bool
    ci_low: float
    ci_high: float


class SequentialTrajectory(BaseModel):
    model_config = ConfigDict(frozen=True)

    alpha: float
    points: list[SequentialPoint]


class ExperimentReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    n_total: int
    outcome_col: str
    treatment_col: str
    srm: SrmReport
    balance: BalanceReport
    raw_estimate: VarianceAdjustedEstimate
    cuped: VarianceAdjustedEstimate
    cupac: VarianceAdjustedEstimate
    sequential: SequentialResult
    recommended_daily_days_saved_pct: float


class ModelBenchmarkRow(BaseModel):
    model_config = ConfigDict(frozen=True)

    model_name: str
    qini: float
    qini_ci_low: float
    qini_ci_high: float
    auuc: float
    aucc: float
    erupt_net_value: float
    decile_calibration_mae: float
    pehe: float | None = None


class BudgetPoint(BaseModel):
    model_config = ConfigDict(frozen=True)

    budget_pct: int
    targeted_count: int
    causal_gross_uplift: float = 0.0
    causal_se: float = 0.0
    churn_gross_uplift: float = 0.0
    causal_net_profit: float
    causal_ci_low: float = 0.0
    causal_ci_high: float = 0.0
    churn_ml_net_profit: float
    random_net_profit: float
    treat_all_net_profit: float


class DecilePoint(BaseModel):
    model_config = ConfigDict(frozen=True)

    decile: int
    label: str
    predicted_uplift: float
    observed_uplift: float
    count: int


class QuadrantSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    persuadables_pct: float
    sure_things_pct: float
    lost_causes_pct: float
    sleeping_dogs_pct: float
    sleeping_dogs_count: int


class RefutationItem(BaseModel):
    model_config = ConfigDict(frozen=True)

    test_name: str
    estimated_effect: float
    refuted_effect: float
    p_value: float
    passed: bool
    summary: str


class SensitivitySummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    robustness_value_rv: float
    robustness_value_alpha: float
    max_confounding_before_flip_pct: float
    interpretation: str


class PolicyRuleSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    dialect: str = "PostgreSQL / DuckDB / BigQuery (ANSI SQL)"
    sql_where_clause: str
    production_sql: str = ""
    rule_lines: list[str]
    predicted_policy_value: float
    sleeping_dogs_blocked: int
