'use client'

import React, { useState } from 'react'
import { Check, CheckCircle2, Copy } from 'lucide-react'
import type {
  DatasetSnapshot,
  RankAgreementRow,
  RuntimeProvenance,
} from '@/types/snapshots'
import { formatDeltaDollars, formatSignedDollars } from '@/lib/format'

interface BenchmarksViewProps {
  dataset: DatasetSnapshot
}

export function BenchmarksView({ dataset }: BenchmarksViewProps) {
  const [copiedSql, setCopiedSql] = useState(false)
  const [showRankMetric, setShowRankMetric] = useState<'spearman' | 'overlap'>('spearman')

  const sqlText =
    dataset.policy_rules.production_sql ||
    `SELECT *\nFROM target_candidates\nWHERE ${dataset.policy_rules.sql_where_clause};`

  const handleCopySql = async () => {
    await navigator.clipboard.writeText(sqlText).catch(() => {})
    setCopiedSql(true)
    setTimeout(() => setCopiedSql(false), 2000)
  }

  const maxAbsDecile = Math.max(
    1e-6,
    ...dataset.deciles.map((d) => Math.abs(d.observed_uplift))
  )

  const rankAgreement = (dataset.extra_meta?.rank_agreement as RankAgreementRow[] | undefined) ?? []
  const winnerRationale = dataset.extra_meta?.winner_rationale as string | undefined
  const provenance = dataset.extra_meta?.runtime_provenance as RuntimeProvenance | undefined

  return (
    <section aria-label="Model Benchmarks, Calibration, and SQL Policy Rules" className="space-y-6">
      <div className="flex flex-col justify-between gap-4 border-b border-atelier-border pb-5 md:flex-row md:items-end">
        <div>
          <p className="editorial-eyebrow">Empirical Validation · {dataset.title}</p>
          <h1 className="mt-1 font-display text-4xl font-normal text-atelier-obsidian">
            Model Proof,{' '}
            <span className="italic text-atelier-gold-text">Calibration &amp; SQL Rules</span>
          </h1>
          <p className="mt-1 text-xs text-atelier-slate sm:text-sm">
            All 7 learners evaluated on identical {provenance?.evaluation_split ?? 'out-of-fold CV'},
            same treatment definition &amp; ${dataset.default_offer_cost.toFixed(2)} offer cost.
          </p>
        </div>

        {provenance && (
          <div className="flex shrink-0 flex-wrap items-center gap-2 text-[11px] tabular-nums">
            <span className="rounded-full border border-atelier-border bg-atelier-card px-3 py-1 text-atelier-obsidian">
              Cached OOF Run: {provenance.benchmark_seconds.toFixed(1)}s
            </span>
            <span className="rounded-full border border-atelier-border bg-atelier-cream px-3 py-1 text-atelier-obsidian">
              Throughput: {provenance.throughput_rows_per_sec.toLocaleString()} rows/s
            </span>
          </div>
        )}
      </div>

      {winnerRationale && (
        <div className="rounded-lg border border-atelier-gold/60 bg-atelier-cream/80 px-4 py-3 text-xs text-atelier-obsidian">
          <strong className="uppercase tracking-wider text-atelier-gold-text">
            Overview Winner Rationale:{' '}
          </strong>
          {winnerRationale}
        </div>
      )}

      {/* Model Leaderboard */}
      <div className="overflow-hidden rounded-xl border border-atelier-border bg-atelier-card">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-atelier-border px-6 py-4">
          <h2 className="font-body text-base font-medium text-atelier-obsidian">
            Cross-Fitted Uplift Leaderboard
          </h2>
          <span className="text-xs text-atelier-slate">
            Parity: Identical treatment split, ${dataset.default_offer_cost.toFixed(2)} cost &amp;
            95% bootstrap CIs
          </span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs tabular-nums">
            <thead className="bg-atelier-alabaster text-atelier-slate">
              <tr className="border-b border-atelier-border">
                <th className="px-6 py-3 font-medium uppercase tracking-wider">Estimator</th>
                <th className="px-4 py-3 text-right font-medium uppercase tracking-wider">Qini</th>
                <th className="px-4 py-3 text-right font-medium uppercase tracking-wider">
                  95% Bootstrap CI
                </th>
                <th className="px-4 py-3 text-right font-medium uppercase tracking-wider">AUCC</th>
                <th className="px-4 py-3 text-right font-medium uppercase tracking-wider">
                  ERUPT Net Value
                </th>
                <th className="px-4 py-3 text-right font-medium uppercase tracking-wider">
                  Cal MAE
                </th>
                <th className="px-6 py-3 text-right font-medium uppercase tracking-wider">PEHE</th>
              </tr>
            </thead>
            <tbody>
              {dataset.models.map((row) => {
                const isBaseline = row.model_name === 'Churn ML Baseline'
                const isBest = row.model_name === dataset.best_model_name
                return (
                  <tr
                    key={row.model_name}
                    className={`border-b border-atelier-border/70 ${
                      isBest
                        ? 'bg-atelier-cream/70 font-medium text-atelier-obsidian'
                        : isBaseline
                          ? 'text-atelier-slate'
                          : 'text-atelier-obsidian'
                    }`}
                  >
                    <td className="px-6 py-3">
                      <span className="inline-flex items-center gap-2">
                        {row.model_name}
                        {isBest && (
                          <span className="rounded bg-atelier-obsidian px-1.5 py-0.5 text-[10px] uppercase tracking-wider text-atelier-alabaster">
                            Best
                          </span>
                        )}
                      </span>
                    </td>
                    <td className="px-4 py-3 text-right">{row.qini.toFixed(4)}</td>
                    <td className="px-4 py-3 text-right text-atelier-slate">
                      [{row.qini_ci_low.toFixed(4)}, {row.qini_ci_high.toFixed(4)}]
                    </td>
                    <td className="px-4 py-3 text-right">{row.aucc.toFixed(4)}</td>
                    <td
                      className={`px-4 py-3 text-right font-semibold ${
                        row.erupt_net_value >= 0
                          ? 'text-atelier-emerald'
                          : 'text-atelier-terracotta'
                      }`}
                    >
                      {formatSignedDollars(row.erupt_net_value)}
                    </td>
                    <td className="px-4 py-3 text-right">
                      {row.decile_calibration_mae.toFixed(4)}
                    </td>
                    <td className="px-6 py-3 text-right text-atelier-slate">
                      {row.pehe !== null ? row.pehe.toFixed(3) : '—'}
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Diverging Decile Calibration + Policy Rank Agreement Matrix */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="rounded-xl border border-atelier-border bg-atelier-card p-6 lg:col-span-5">
          <span className="editorial-eyebrow text-atelier-slate">
            {dataset.best_model_name} Validation
          </span>
          <h2 className="mt-1 font-body text-base font-medium text-atelier-obsidian">
            Observed Uplift by Predicted Decile (D1 → D10)
          </h2>
          <p className="mt-0.5 text-xs text-atelier-slate">
            Positive Persuadables grow right; negative Sleeping Dogs grow left from center 0.
          </p>

          <div className="mt-4 space-y-2 text-xs tabular-nums">
            {dataset.deciles.map((d) => {
              const halfPct = Math.min(100, (Math.abs(d.observed_uplift) / maxAbsDecile) * 100)
              const isPos = d.observed_uplift >= 0
              return (
                <div key={d.label} className="grid grid-cols-12 items-center gap-2">
                  <span className="col-span-2 font-medium text-atelier-obsidian">{d.label}</span>
                  <div className="col-span-7 grid grid-cols-2 items-center rounded bg-atelier-alabaster px-1 py-1">
                    <div className="flex justify-end border-r border-atelier-charcoal/30 pr-1">
                      {!isPos && (
                        <div
                          className="h-3 rounded-l-sm bg-atelier-terracotta"
                          style={{ width: `${Math.max(6, halfPct)}%` }}
                        />
                      )}
                    </div>
                    <div className="flex justify-start pl-1">
                      {isPos && (
                        <div
                          className={`h-3 rounded-r-sm ${
                            d.decile <= 2 ? 'bg-atelier-emerald' : 'bg-atelier-gold'
                          }`}
                          style={{ width: `${Math.max(6, halfPct)}%` }}
                        />
                      )}
                    </div>
                  </div>
                  <span
                    className={`col-span-3 text-right font-medium ${
                      isPos ? 'text-atelier-emerald' : 'text-atelier-terracotta'
                    }`}
                  >
                    {formatDeltaDollars(d.observed_uplift, 2)}
                  </span>
                </div>
              )
            })}
          </div>
        </div>

        <div className="space-y-6 lg:col-span-7">
          {/* Spearman & Top-35% Agreement Matrix */}
          {rankAgreement.length > 0 && (
            <div className="rounded-xl border border-atelier-border bg-atelier-card p-6">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <span className="editorial-eyebrow text-atelier-slate">
                    Policy Stability Check
                  </span>
                  <h2 className="mt-1 font-body text-base font-medium text-atelier-obsidian">
                    Cross-Learner Rank Agreement &amp; Churn Divergence
                  </h2>
                </div>
                <div className="inline-flex rounded border border-atelier-border bg-atelier-alabaster p-0.5 text-[11px]">
                  <button
                    type="button"
                    onClick={() => setShowRankMetric('spearman')}
                    className={`cursor-pointer rounded px-2.5 py-1 font-medium ${
                      showRankMetric === 'spearman'
                        ? 'bg-atelier-obsidian text-atelier-alabaster'
                        : 'text-atelier-slate'
                    }`}
                  >
                    Spearman ρ
                  </button>
                  <button
                    type="button"
                    onClick={() => setShowRankMetric('overlap')}
                    className={`cursor-pointer rounded px-2.5 py-1 font-medium ${
                      showRankMetric === 'overlap'
                        ? 'bg-atelier-obsidian text-atelier-alabaster'
                        : 'text-atelier-slate'
                    }`}
                  >
                    Top-35% Overlap
                  </button>
                </div>
              </div>

              <div className="mt-4 overflow-x-auto">
                <table className="w-full text-center text-[11px] tabular-nums">
                  <thead>
                    <tr className="border-b border-atelier-border text-atelier-slate">
                      <th className="py-2 pr-2 text-left font-medium">Model</th>
                      {rankAgreement.map((col) => (
                        <th key={col.model_name} className="px-2 py-2 font-medium">
                          {col.model_name.replace(' Baseline', '').replace(' (R-Learner)', '')}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {rankAgreement.map((row) => (
                      <tr key={row.model_name} className="border-b border-atelier-border/60">
                        <td className="py-2 pr-2 text-left font-medium text-atelier-obsidian">
                          {row.model_name.replace(' Baseline', '').replace(' (R-Learner)', '')}
                        </td>
                        {rankAgreement.map((col) => {
                          const cell = row.peers[col.model_name]
                          const val =
                            showRankMetric === 'spearman'
                              ? cell?.spearman ?? 0
                              : cell?.top35_overlap_pct ?? 0
                          const strong =
                            showRankMetric === 'spearman' ? val >= 0.65 : val >= 50
                          return (
                            <td
                              key={col.model_name}
                              className={`px-2 py-2 ${
                                row.model_name === col.model_name
                                  ? 'bg-atelier-alabaster text-atelier-slate'
                                  : strong
                                    ? 'bg-atelier-emerald-tint font-semibold text-atelier-emerald'
                                    : 'text-atelier-slate'
                              }`}
                            >
                              {showRankMetric === 'spearman'
                                ? val.toFixed(2)
                                : `${val.toFixed(0)}%`}
                            </td>
                          )
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* DoWhy Refutation & Sensitivity */}
          <div className="rounded-xl border border-atelier-border bg-atelier-card p-6">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <span className="editorial-eyebrow text-atelier-slate">
                  Causal Robustness &amp; OVB Sensitivity
                </span>
                <h2 className="mt-1 font-body text-base font-medium text-atelier-obsidian">
                  Pre-Deployment Refutation Gates
                </h2>
              </div>
              <span className="rounded-full bg-atelier-cream px-3 py-1 text-xs font-medium tabular-nums text-atelier-obsidian">
                Sensitivity RV ={' '}
                {(dataset.refutation.sensitivity.robustness_value_rv * 100).toFixed(1)}%
              </span>
            </div>

            <div className="mt-3 space-y-2 text-xs">
              {dataset.refutation.tests.map((test) => (
                <div
                  key={test.test_name}
                  className="flex flex-wrap items-center justify-between gap-2 rounded border border-atelier-border bg-atelier-alabaster px-3.5 py-2"
                >
                  <div>
                    <div className="font-medium text-atelier-obsidian">{test.test_name}</div>
                    <div className="text-atelier-slate">{test.summary}</div>
                  </div>
                  <div className="flex items-center gap-3 tabular-nums">
                    <span className="text-atelier-slate">
                      Est: {test.estimated_effect.toFixed(2)} → Ref: {test.refuted_effect.toFixed(2)}
                    </span>
                    <span className="inline-flex items-center gap-1 rounded-full bg-atelier-emerald-tint px-2.5 py-0.5 font-semibold text-atelier-emerald">
                      <CheckCircle2 className="h-3 w-3" aria-hidden="true" />
                      {test.passed ? 'PASS' : 'CHECK'}
                    </span>
                  </div>
                </div>
              ))}
            </div>
            <p className="mt-2.5 text-xs leading-relaxed text-atelier-slate">
              {dataset.refutation.sensitivity.interpretation}
            </p>
          </div>
        </div>
      </div>

      {/* Full-Width 5-Point Audited Production SQL & Parameter Block */}
      <div className="rounded-xl border border-atelier-border bg-atelier-cream p-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <span className="editorial-eyebrow text-atelier-obsidian">
              Distilled Policy Tree ·{' '}
              {dataset.policy_rules.dialect ?? 'PostgreSQL / DuckDB / BigQuery (ANSI SQL)'}
            </span>
            <h2 className="mt-1 font-body text-base font-medium text-atelier-obsidian">
              5-Point Audited Production Targeting Query
            </h2>
            <p className="mt-0.5 text-xs text-atelier-slate">
              Enforces <code className="font-mono">ROW_NUMBER()</code> grain deduplication,{' '}
              <code className="font-mono">NULLIF</code> /{' '}
              <code className="font-mono">GREATEST(0.02, LEAST(0.98))</code> clamping, pre-rank{' '}
              <code className="font-mono">tau_hat &gt; unit_cost</code> Sleeping-Dog guard,{' '}
              <code className="font-mono">split = &apos;val&apos;</code> parity &amp; deterministic{' '}
              <code className="font-mono">unit_id ASC</code> tie-breaking.
            </p>
          </div>
          <button
            type="button"
            onClick={handleCopySql}
            className="inline-flex cursor-pointer items-center gap-1.5 rounded bg-atelier-obsidian px-3.5 py-2 text-xs font-medium uppercase tracking-wider text-atelier-alabaster transition-colors hover:bg-atelier-charcoal"
          >
            {copiedSql ? (
              <>
                <Check className="h-3.5 w-3.5" aria-hidden="true" />
                Copied SQL
              </>
            ) : (
              <>
                <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                Copy Production SQL
              </>
            )}
          </button>
        </div>

        <pre className="mt-3 overflow-x-auto rounded border border-atelier-border bg-atelier-obsidian p-4 font-mono text-xs leading-relaxed text-atelier-alabaster">
          {sqlText}
        </pre>

        <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 text-xs text-atelier-slate">
          <span>
            Excludes{' '}
            <strong className="text-atelier-terracotta">
              {dataset.policy_rules.sleeping_dogs_blocked.toLocaleString()} negative-ROI users
            </strong>{' '}
            before spend accumulation.
          </span>
          <span className="tabular-nums">
            Projected Net Policy Value:{' '}
            <strong className="text-atelier-emerald">
              {formatSignedDollars(dataset.policy_rules.predicted_policy_value)}
            </strong>
          </span>
        </div>
      </div>
    </section>
  )
}
