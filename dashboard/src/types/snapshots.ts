export interface SrmSliceResult {
  column: string
  segment_value: string
  observed_counts: Record<string, number>
  expected_ratios: Record<string, number>
  chi2_stat: number
  p_value: number
  adjusted_p_value: number
  passed: boolean
}

export interface SrmReport {
  passed: boolean
  chi2_stat: number
  p_value: number
  total_samples: number
  observed_counts: Record<string, number>
  expected_counts: Record<string, number>
  observed_ratios: Record<string, number>
  expected_ratios: Record<string, number>
  failing_slices: SrmSliceResult[]
}

export interface CovariateBalanceItem {
  feature: string
  mean_control: number
  mean_treated: number
  smd: number
  abs_smd: number
}

export interface PropensityBin {
  bin_label: string
  midpoint: number
  control_pct: number
  treated_pct: number
}

export interface BalanceReport {
  balanced: boolean
  max_abs_smd: number
  mean_abs_smd: number
  ess_ratio: number
  overlap_retained_pct: number
  items: CovariateBalanceItem[]
  propensity_bins?: PropensityBin[]
}

export interface VarianceAdjustedEstimate {
  method: string
  ate: number
  se: number
  ci_low: number
  ci_high: number
  p_value: number
  raw_se: number
  variance_reduction_pct: number
  sample_size_savings_pct: number
  significant: boolean
}

export interface SequentialResult {
  n_total: number
  n_control: number
  n_treated: number
  ate: number
  se: number
  naive_p_value: number
  naive_significant: boolean
  msprt_lambda: number
  always_valid_p_value: number
  ci_low: number
  ci_high: number
  significant: boolean
}

export interface SequentialPoint {
  step_n: number
  ate: number
  naive_p_value: number
  naive_significant: boolean
  msprt_lambda: number
  always_valid_p_value: number
  msprt_significant: boolean
  ci_low: number
  ci_high: number
}

export interface SequentialTrajectory {
  alpha: number
  points: SequentialPoint[]
}

export interface ExperimentReport {
  n_total: number
  outcome_col: string
  treatment_col: string
  srm: SrmReport
  balance: BalanceReport
  raw_estimate: VarianceAdjustedEstimate
  cuped: VarianceAdjustedEstimate
  cupac: VarianceAdjustedEstimate
  sequential: SequentialResult
  recommended_daily_days_saved_pct: number
}

export interface ModelBenchmarkRow {
  model_name: string
  qini: number
  qini_ci_low: number
  qini_ci_high: number
  auuc: number
  aucc: number
  erupt_net_value: number
  decile_calibration_mae: number
  pehe: number | null
}

export interface BudgetPoint {
  budget_pct: number
  targeted_count: number
  causal_gross_uplift: number
  causal_se?: number
  churn_gross_uplift: number
  causal_net_profit: number
  causal_ci_low?: number
  causal_ci_high?: number
  churn_ml_net_profit: number
  random_net_profit: number
  treat_all_net_profit: number
}

export interface DecilePoint {
  decile: number
  label: string
  predicted_uplift: number
  observed_uplift: number
  count: number
}

export interface QuadrantSummary {
  persuadables_pct: number
  sure_things_pct: number
  lost_causes_pct: number
  sleeping_dogs_pct: number
  sleeping_dogs_count: number
}

export interface RefutationItem {
  test_name: string
  estimated_effect: number
  refuted_effect: number
  p_value: number
  passed: boolean
  summary: string
}

export interface SensitivitySummary {
  robustness_value_rv: number
  robustness_value_alpha: number
  max_confounding_before_flip_pct: number
  interpretation: string
}

export interface PolicyRuleSummary {
  dialect?: string
  sql_where_clause: string
  production_sql?: string
  rule_lines: string[]
  predicted_policy_value: number
  sleeping_dogs_blocked: number
}

export interface MultiArmGridPoint {
  budget_pct: number
  total_users: number
  budget_cap_usd: number
  spent_usd: number
  holdout_no_email: number
  assigned_mens_email: number
  assigned_womens_email: number
}

export interface RankAgreementCell {
  spearman: number
  top35_overlap_pct: number
}

export interface RankAgreementRow {
  model_name: string
  peers: Record<string, RankAgreementCell>
}

export interface RuntimeProvenance {
  evaluation_split: string
  benchmark_seconds: number
  throughput_rows_per_sec: number
  msprt_alpha: number
  msprt_looks: number
  msprt_prior_phi: number
}

export interface DatasetSnapshot {
  dataset_id: string
  title: string
  subtitle: string
  n_rows: number
  total_corpus_rows: number
  default_offer_cost: number
  slider_config: {
    min_cost: number
    max_cost: number
    step_cost: number
  }
  best_model_name: string
  experiment: ExperimentReport
  corrupted_srm_demo: {
    corrupted_slice_col: string
    corrupted_slice_val: string
    report: SrmReport
  } | null
  aa_peeking_trajectory: SequentialTrajectory
  models: ModelBenchmarkRow[]
  budget_grid: BudgetPoint[]
  deciles: DecilePoint[]
  quadrants: QuadrantSummary
  refutation: {
    tests: RefutationItem[]
    sensitivity: SensitivitySummary
  }
  policy_rules: PolicyRuleSummary
  extra_meta: Record<string, unknown>
}

export interface SnapshotsPayload {
  schema_version: string
  generated_by: string
  datasets: Record<string, DatasetSnapshot>
}
