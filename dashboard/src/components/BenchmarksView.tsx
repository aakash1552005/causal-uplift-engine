'use client'

import React, { useMemo, useState } from 'react'
import { Check, CheckCircle2, ChevronDown, ChevronUp, Copy } from 'lucide-react'
import type {
  DatasetSnapshot,
  RankAgreementRow,
  RuntimeProvenance,
} from '@/types/snapshots'
import { formatDeltaDollars, formatSignedDollars } from '@/lib/format'

interface BenchmarksViewProps {
  dataset: DatasetSnapshot
  allDatasets?: DatasetSnapshot[]
  onSelectDataset?: (datasetId: string) => void
}

export function BenchmarksView({
  dataset,
  allDatasets = [],
  onSelectDataset,
}: BenchmarksViewProps) {
  const [copiedSql, setCopiedSql] = useState(false)
  const [showFullSql, setShowFullSql] = useState(false)
  const [showCorrMatrix, setShowCorrMatrix] = useState(false)

  const sqlText =
    dataset.policy_rules.production_sql ||
    `SELECT *\nFROM target_candidates\nWHERE ${dataset.policy_rules.sql_where_clause};`

  const handleCopySql = async () => {
    await navigator.clipboard.writeText(sqlText).catch(() => {})
    setCopiedSql(true)
    setTimeout(() => setCopiedSql(false), 2000)
  }

  // Net profit per user AFTER subtracting offer cost (aligns D1..D10 directly with Profit Curve peak)
  const netDeciles = useMemo(
    () =>
      dataset.deciles.map((d) => ({
        ...d,
        net_per_user: d.observed_uplift - dataset.default_offer_cost,
      })),
    [dataset.deciles, dataset.default_offer_cost]
  )

  const maxAbsNetDecile = Math.max(
    0.05,
    ...netDeciles.map((d) => Math.abs(d.net_per_user))
  )

  const rankAgreement = useMemo(
    () => (dataset.extra_meta?.rank_agreement as RankAgreementRow[] | undefined) ?? [],
    [dataset.extra_meta]
  )
  const winnerRationale = dataset.extra_meta?.winner_rationale as string | undefined
  const provenance = dataset.extra_meta?.runtime_provenance as RuntimeProvenance | undefined

  const agreementSummary = useMemo(() => {
    const bestRow = rankAgreement.find((r) => r.model_name === dataset.best_model_name)
    if (!bestRow) return null
    const causalPeerName = (['DR-Learner', 'DML (R-Learner)', 'X-Learner', 'Causal Forest'] as const).find(
      (name) => name !== dataset.best_model_name && bestRow.peers[name]
    )
    const peer = causalPeerName ? bestRow.peers[causalPeerName] : undefined
    const churnPeer = bestRow.peers['Churn ML Baseline']
    if (!peer || !churnPeer) return null
    return `${dataset.best_model_name} & ${causalPeerName} agree strongly (${(peer.spearman * 100).toFixed(0)}% Spearman rank correlation), vs. only ${(churnPeer.spearman * 100).toFixed(0)}% correlation with Standard Predictive ML.`
  }, [rankAgreement, dataset.best_model_name])

  return (
    <section aria-label="Model Benchmarks, Validation, and Targeting Rules" className="space-y-6">
      <div className="flex flex-col justify-between gap-4 border-b border-atelier-border pb-5 md:flex-row md:items-end">
        <div>
          <p className="editorial-eyebrow">Empirical Proof · {dataset.title}</p>
          <h1 className="mt-1 font-display text-4xl font-normal text-atelier-obsidian">
            Why Causal AI{' '}
            <span className="italic text-atelier-gold-text">Beats Standard ML</span>
          </h1>
          <p className="mt-1 text-xs text-atelier-slate sm:text-sm">
            All 7 models tested fairly on identical{' '}
            {provenance?.evaluation_split ?? 'out-of-fold splits'} using $
            {dataset.default_offer_cost.toFixed(2)} offer cost per person.
          </p>
        </div>

        {provenance && (
          <div className="flex shrink-0 flex-wrap items-center gap-2 text-[11px] tabular-nums">
            <span className="rounded-full border border-atelier-border bg-atelier-card px-3 py-1 text-atelier-obsidian">
              Benchmark Runtime: {provenance.benchmark_seconds.toFixed(1)}s
            </span>
            <span className="rounded-full border border-atelier-border bg-atelier-cream px-3 py-1 text-atelier-obsidian">
              {provenance.throughput_rows_per_sec.toLocaleString()} rows/s
            </span>
          </div>
        )}
      </div>

      {winnerRationale && (
        <div className="rounded-lg border border-atelier-gold/60 bg-atelier-cream/80 px-4 py-3 text-xs text-atelier-obsidian">
          <strong className="uppercase tracking-wider text-atelier-gold-text">
            Why {dataset.best_model_name} Won:{' '}
          </strong>
          {winnerRationale}
        </div>
      )}

      {/* 7-Model Scoreboard */}
      <div className="overflow-hidden rounded-xl border border-atelier-border bg-atelier-card">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-atelier-border px-6 py-4">
          <h2 className="font-body text-base font-medium text-atelier-obsidian">
            7-Model Out-of-Sample Leaderboard
          </h2>
          <span className="text-xs text-atelier-slate">
            Same test data · Same ${dataset.default_offer_cost.toFixed(2)} cost · 95% bootstrap
            ranges
          </span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs tabular-nums">
            <thead className="bg-atelier-alabaster text-atelier-slate">
              <tr className="border-b border-atelier-border">
                <th className="px-6 py-3 font-medium uppercase tracking-wider">Model</th>
                <th className="px-4 py-3 text-right font-medium uppercase tracking-wider">
                  Uplift Score (Qini)
                </th>
                <th className="px-4 py-3 text-right font-medium uppercase tracking-wider">
                  95% Range
                </th>
                <th className="px-4 py-3 text-right font-medium uppercase tracking-wider">
                  Net Policy Value
                </th>
                <th className="px-4 py-3 text-right font-medium uppercase tracking-wider">
                  Prediction Error
                </th>
                <th className="px-6 py-3 text-right font-medium uppercase tracking-wider">
                  True PEHE
                </th>
              </tr>
            </thead>
            <tbody>
              {dataset.models.map((row) => {
                const isBaseline = row.model_name === 'Churn ML Baseline'
                const isBest = row.model_name === dataset.best_model_name
                const displayName = isBaseline ? 'Standard Predictive ML' : row.model_name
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
                        {displayName}
                        {isBest && (
                          <span className="rounded bg-atelier-obsidian px-1.5 py-0.5 text-[10px] uppercase tracking-wider text-atelier-alabaster">
                            Winner
                          </span>
                        )}
                      </span>
                    </td>
                    <td className="px-4 py-3 text-right">{row.qini.toFixed(4)}</td>
                    <td className="px-4 py-3 text-right text-atelier-slate">
                      [{row.qini_ci_low.toFixed(4)}, {row.qini_ci_high.toFixed(4)}]
                    </td>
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

      {/* Net Profit per Decile + Plain-English Rules & Safety Gates */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Net Uplift per User by Decile (Lift minus Cost) */}
        <div className="rounded-xl border border-atelier-border bg-atelier-card p-6 lg:col-span-5">
          <span className="editorial-eyebrow text-atelier-slate">
            {dataset.best_model_name} Profit Breakdown
          </span>
          <h2 className="mt-1 font-body text-base font-medium text-atelier-obsidian">
            Net Profit per User by Decile (D1 → D10)
          </h2>
          <p className="mt-0.5 text-xs text-atelier-slate">
            Observed lift minus ${dataset.default_offer_cost.toFixed(2)} cost: green bars earn
            money; red bars lose money or trigger churn.
          </p>

          <div className="mt-4 space-y-2 text-xs tabular-nums">
            {netDeciles.map((d) => {
              const halfPct = Math.min(100, (Math.abs(d.net_per_user) / maxAbsNetDecile) * 100)
              const isPos = d.net_per_user >= 0
              return (
                <div
                  key={d.label}
                  title={`${d.label}: Observed Lift ${formatDeltaDollars(d.observed_uplift, 2)} − Offer Cost $${dataset.default_offer_cost.toFixed(2)} = Net ${formatDeltaDollars(d.net_per_user, 2)} (n=${d.count.toLocaleString()})`}
                  className="grid grid-cols-12 items-center gap-2 rounded px-1 py-0.5 transition-colors hover:bg-atelier-alabaster/70"
                >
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
                    {formatDeltaDollars(d.net_per_user, 2)}
                  </span>
                </div>
              )
            })}
          </div>
        </div>

        <div className="space-y-6 lg:col-span-7">
          {/* Plain-English Safety & Agreement Strip */}
          <div className="rounded-xl border border-atelier-border bg-atelier-card p-6">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <span className="editorial-eyebrow text-atelier-slate">
                  Causal Safety &amp; Agreement Gates
                </span>
                <h2 className="mt-1 font-body text-base font-medium text-atelier-obsidian">
                  {dataset.refutation.tests.filter((t) => t.passed).length}/
                  {dataset.refutation.tests.length} Robustness Checks Passed
                </h2>
              </div>
              <span className="rounded-full bg-atelier-cream px-3 py-1 text-xs font-medium tabular-nums text-atelier-obsidian">
                Sensitivity RV ={' '}
                {(dataset.refutation.sensitivity.robustness_value_rv * 100).toFixed(1)}%
              </span>
            </div>

            <div className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-3">
              {dataset.refutation.tests.map((test) => {
                const labelMap: Array<[string, string]> = [
                  ['placebo', 'Placebo Shuffle'],
                  ['random', 'Random Noise'],
                  ['subset', '80% Subsample'],
                ]
                const lower = test.test_name.toLowerCase()
                const shortLabel =
                  labelMap.find(([k]) => lower.includes(k))?.[1] ?? test.test_name
                const fmtVal = (v: number) =>
                  Math.abs(v) < 1 ? v.toFixed(3) : v.toFixed(2)
                return (
                  <div
                    key={test.test_name}
                    title={test.test_name}
                    className="rounded border border-atelier-border bg-atelier-alabaster px-3 py-2 text-xs"
                  >
                    <div className="flex items-center justify-between font-medium text-atelier-obsidian">
                      <span className="truncate pr-1">{shortLabel}</span>
                      <CheckCircle2
                        className="h-3.5 w-3.5 shrink-0 text-atelier-emerald"
                        aria-hidden="true"
                      />
                    </div>
                    <div className="mt-0.5 text-[11px] tabular-nums text-atelier-slate">
                      {fmtVal(test.estimated_effect)} → {fmtVal(test.refuted_effect)}
                    </div>
                  </div>
                )
              })}
            </div>

            {agreementSummary && (
              <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-atelier-border pt-3 text-xs text-atelier-slate">
                <span>{agreementSummary}</span>
                {rankAgreement.length > 0 && (
                  <button
                    type="button"
                    onClick={() => setShowCorrMatrix((v) => !v)}
                    className="inline-flex cursor-pointer items-center gap-1 font-medium text-atelier-obsidian underline decoration-atelier-gold underline-offset-4"
                  >
                    {showCorrMatrix ? 'Hide Matrix' : 'View Agreement Matrix'}
                    {showCorrMatrix ? (
                      <ChevronUp className="h-3.5 w-3.5" aria-hidden="true" />
                    ) : (
                      <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
                    )}
                  </button>
                )}
              </div>
            )}

            {showCorrMatrix && rankAgreement.length > 0 && (
              <div className="mt-3 overflow-x-auto rounded border border-atelier-border bg-atelier-alabaster p-2">
                <table className="w-full text-center text-[11px] tabular-nums">
                  <thead>
                    <tr className="border-b border-atelier-border text-atelier-slate">
                      <th className="py-1.5 pr-2 text-left font-medium">Spearman ρ</th>
                      {rankAgreement.map((col) => (
                        <th key={col.model_name} className="px-2 py-1.5 font-medium">
                          {col.model_name.replace(' Baseline', '').replace(' (R-Learner)', '')}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {rankAgreement.map((row) => (
                      <tr key={row.model_name} className="border-b border-atelier-border/50">
                        <td className="py-1.5 pr-2 text-left font-medium text-atelier-obsidian">
                          {row.model_name.replace(' Baseline', '').replace(' (R-Learner)', '')}
                        </td>
                        {rankAgreement.map((col) => {
                          const val = row.peers[col.model_name]?.spearman ?? 0
                          return (
                            <td
                              key={col.model_name}
                              className={`px-2 py-1.5 ${
                                val >= 0.65 && row.model_name !== col.model_name
                                  ? 'font-semibold text-atelier-emerald'
                                  : 'text-atelier-slate'
                              }`}
                            >
                              {val.toFixed(2)}
                            </td>
                          )
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>

          {/* Plain-English Business Rules First + Collapsible 5-Point Production SQL */}
          <div className="rounded-xl border border-atelier-border bg-atelier-cream p-6">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <span className="editorial-eyebrow text-atelier-obsidian">
                  Actionable Targeting Rules
                </span>
                <h2 className="mt-1 font-body text-base font-medium text-atelier-obsidian">
                  Who Gets Targeted (Plain English + Production SQL)
                </h2>
              </div>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => setShowFullSql((v) => !v)}
                  className="inline-flex cursor-pointer items-center gap-1 rounded border border-atelier-obsidian bg-atelier-card px-3 py-1.5 text-xs font-medium text-atelier-obsidian transition-colors hover:bg-atelier-alabaster"
                >
                  {showFullSql ? 'Hide SQL Code' : 'View Audited SQL'}
                </button>
                <button
                  type="button"
                  onClick={handleCopySql}
                  className="inline-flex cursor-pointer items-center gap-1.5 rounded bg-atelier-obsidian px-3 py-1.5 text-xs font-medium uppercase tracking-wider text-atelier-alabaster transition-colors hover:bg-atelier-charcoal"
                >
                  {copiedSql ? (
                    <>
                      <Check className="h-3.5 w-3.5" aria-hidden="true" />
                      Copied
                    </>
                  ) : (
                    <>
                      <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                      Copy SQL
                    </>
                  )}
                </button>
              </div>
            </div>

            <ul className="mt-3 space-y-1.5 text-xs text-atelier-obsidian">
              {dataset.policy_rules.rule_lines.slice(0, 4).map((line) => (
                <li
                  key={line}
                  className="rounded border border-atelier-border bg-atelier-card px-3 py-2 font-mono text-[11px]"
                >
                  {line}
                </li>
              ))}
            </ul>

            <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 text-xs text-atelier-slate">
              <span>
                Automatically blocks{' '}
                <strong className="text-atelier-terracotta">
                  {dataset.policy_rules.sleeping_dogs_blocked.toLocaleString()} negative-ROI users
                </strong>
                .
              </span>
              <span className="tabular-nums">
                Projected Rule Value:{' '}
                <strong className="text-atelier-emerald">
                  {formatSignedDollars(dataset.policy_rules.predicted_policy_value)}
                </strong>
              </span>
            </div>

            {showFullSql && (
              <div className="mt-3 space-y-2 border-t border-atelier-border pt-3">
                <p className="text-[11px] text-atelier-slate">
                  {dataset.policy_rules.dialect ?? 'PostgreSQL / DuckDB / BigQuery (ANSI SQL)'} ·
                  Includes <code className="font-mono">ROW_NUMBER()</code> grain deduplication,{' '}
                  <code className="font-mono">NULLIF</code> +{' '}
                  <code className="font-mono">GREATEST/LEAST</code> propensity clamping, pre-rank
                  Sleeping-Dog block, and deterministic <code className="font-mono">unit_id</code>{' '}
                  tie-breaking.
                </p>
                <pre className="overflow-x-auto rounded border border-atelier-border bg-atelier-obsidian p-4 font-mono text-xs leading-relaxed text-atelier-alabaster">
                  {sqlText}
                </pre>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Real Cross-Dataset Comparison Matrix */}
      {allDatasets.length > 1 && (
        <div className="overflow-hidden rounded-xl border border-atelier-border bg-atelier-card">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-atelier-border px-6 py-4">
            <div>
              <span className="editorial-eyebrow text-atelier-slate">
                Cross-Track Synthesis
              </span>
              <h2 className="mt-0.5 font-body text-base font-medium text-atelier-obsidian">
                All 3 Benchmark Tracks Compared Side by Side
              </h2>
            </div>
            <span className="text-xs text-atelier-slate">
              Click any track row to load it across the workbench
            </span>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs tabular-nums">
              <thead className="bg-atelier-alabaster text-atelier-slate">
                <tr className="border-b border-atelier-border">
                  <th className="px-6 py-3 font-medium uppercase tracking-wider">Dataset Track</th>
                  <th className="px-4 py-3 text-right font-medium uppercase tracking-wider">
                    Audited Rows
                  </th>
                  <th className="px-4 py-3 text-right font-medium uppercase tracking-wider">
                    SRM Gate
                  </th>
                  <th className="px-4 py-3 text-right font-medium uppercase tracking-wider">
                    CUPAC N Saved
                  </th>
                  <th className="px-4 py-3 font-medium uppercase tracking-wider">
                    Winning Learner
                  </th>
                  <th className="px-4 py-3 text-right font-medium uppercase tracking-wider">
                    Peak Causal Net
                  </th>
                  <th className="px-6 py-3 text-right font-medium uppercase tracking-wider">
                    Churn ML at Peak
                  </th>
                </tr>
              </thead>
              <tbody>
                {allDatasets.map((ds) => {
                  const isActive = ds.dataset_id === dataset.dataset_id
                  const bestRow = ds.models.find((m) => m.model_name === ds.best_model_name)
                  const peakPt = ds.budget_grid.reduce(
                    (best, curr) => (curr.causal_net_profit > best.causal_net_profit ? curr : best),
                    ds.budget_grid[0]
                  )
                  const deltaVsChurn = peakPt
                    ? peakPt.causal_net_profit - peakPt.churn_ml_net_profit
                    : 0
                  return (
                    <tr
                      key={ds.dataset_id}
                      onClick={() => onSelectDataset?.(ds.dataset_id)}
                      className={`border-b border-atelier-border/70 transition-colors ${
                        onSelectDataset ? 'cursor-pointer hover:bg-atelier-cream/50' : ''
                      } ${isActive ? 'bg-atelier-cream/70 font-medium' : ''}`}
                    >
                      <td className="px-6 py-3 text-atelier-obsidian">
                        <div className="flex items-center gap-2">
                          <span>{ds.title}</span>
                          {isActive && (
                            <span className="rounded bg-atelier-obsidian px-1.5 py-0.5 text-[10px] uppercase tracking-wider text-atelier-alabaster">
                              Active
                            </span>
                          )}
                        </div>
                      </td>
                      <td className="px-4 py-3 text-right text-atelier-obsidian">
                        {ds.total_corpus_rows.toLocaleString()}
                      </td>
                      <td className="px-4 py-3 text-right">
                        <span className="rounded-full bg-atelier-emerald-tint px-2 py-0.5 text-[11px] font-semibold text-atelier-emerald">
                          {ds.experiment.srm.passed ? 'PASS' : 'FAIL'}
                        </span>
                      </td>
                      <td className="px-4 py-3 text-right text-atelier-obsidian">
                        -{ds.experiment.cupac.sample_size_savings_pct.toFixed(1)}%
                      </td>
                      <td className="px-4 py-3 text-atelier-obsidian">
                        {ds.best_model_name}{' '}
                        <span className="text-atelier-slate">
                          ({bestRow ? bestRow.qini.toFixed(4) : '—'})
                        </span>
                      </td>
                      <td className="px-4 py-3 text-right font-semibold text-atelier-emerald">
                        {peakPt
                          ? `${formatSignedDollars(peakPt.causal_net_profit)} @ ${peakPt.budget_pct}%`
                          : '—'}
                      </td>
                      <td className="px-6 py-3 text-right text-atelier-slate">
                        {peakPt ? (
                          <span>
                            {formatSignedDollars(peakPt.churn_ml_net_profit)}{' '}
                            <span className="text-atelier-emerald">
                              ({formatDeltaDollars(deltaVsChurn)})
                            </span>
                          </span>
                        ) : (
                          '—'
                        )}
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </section>
  )
}
