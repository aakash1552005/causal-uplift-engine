'use client'

import React, { useMemo, useState } from 'react'
import { ArrowRight } from 'lucide-react'
import type { DatasetSnapshot, MultiArmGridPoint } from '@/types/snapshots'
import { ProfitCurveChart, type ProfitSeriesPoint } from '@/components/ProfitCurveChart'
import { computeHeroKpiMetrics, formatDeltaDollars, formatSignedDollars } from '@/lib/format'

interface OverviewStudioProps {
  dataset: DatasetSnapshot
  onJumpToBenchmarks: () => void
}

function getDefaultBudgetPct(dataset: DatasetSnapshot): number {
  if (!dataset.budget_grid.length) return 35
  const peak = dataset.budget_grid.reduce((best, curr) => {
    const currNet = curr.causal_gross_uplift - curr.targeted_count * dataset.default_offer_cost
    const bestNet = best.causal_gross_uplift - best.targeted_count * dataset.default_offer_cost
    return currNet > bestNet ? curr : best
  })
  return Math.min(35, peak.budget_pct)
}

export function OverviewStudio({ dataset, onJumpToBenchmarks }: OverviewStudioProps) {
  const [budgetPct, setBudgetPct] = useState<number>(() => getDefaultBudgetPct(dataset))
  const [offerCost, setOfferCost] = useState<number>(dataset.default_offer_cost)

  const [prevDatasetId, setPrevDatasetId] = useState<string>(dataset.dataset_id)
  if (dataset.dataset_id !== prevDatasetId) {
    setPrevDatasetId(dataset.dataset_id)
    setOfferCost(dataset.default_offer_cost)
    setBudgetPct(getDefaultBudgetPct(dataset))
  }

  const series: ProfitSeriesPoint[] = useMemo(() => {
    const nRows = dataset.n_rows
    const treatAllGross =
      dataset.budget_grid[dataset.budget_grid.length - 1]?.causal_gross_uplift ?? 0
    return dataset.budget_grid.map((pt) => {
      const k = pt.targeted_count
      const costTotal = offerCost * k
      const net = pt.causal_gross_uplift - costTotal
      const margin = 1.96 * (pt.causal_se ?? 0)
      return {
        budgetPct: pt.budget_pct,
        targetedCount: k,
        causalNet: net,
        causalCiLow: net - margin,
        causalCiHigh: net + margin,
        churnNet: pt.churn_gross_uplift - costTotal,
        randomNet: treatAllGross * (k / nRows) - costTotal,
      }
    })
  }, [dataset, offerCost])

  const defaultBudgetPct = useMemo(() => getDefaultBudgetPct(dataset), [dataset])
  const activePoint =
    series.find((s) => s.budgetPct === budgetPct) ?? series[Math.min(6, series.length - 1)]
  const treatAllPoint = series[series.length - 1]
  const { causalRounded, churnRounded, dollarDeltaVsChurn, pctDeltaVsChurn } = computeHeroKpiMetrics(
    activePoint?.causalNet ?? 0,
    activePoint?.churnNet ?? 0
  )
  const treatAllRounded = Math.round(treatAllPoint?.causalNet ?? 0)
  const activeSpendTotal = Math.round((activePoint?.targetedCount ?? 0) * offerCost)
  const isModified =
    budgetPct !== defaultBudgetPct || Math.abs(offerCost - dataset.default_offer_cost) > 1e-6

  const wasteSavedPct = 100 - budgetPct

  const datasetExplainer: Record<string, string> = {
    hillstrom:
      "Real store experiment: 64,000 online shoppers split fairly into Men's Promo, Women's Promo, or No Email (spending capped cleanly at the 99.5th percentile).",
    synthetic:
      'Controlled simulation: 12,000 customers with known true outcomes, separating loyal buyers from customers who cancel if bugged.',
    criteo:
      'Real ad benchmark: 13.98M ad sessions processed out-of-core via DuckDB (180k sample; $12.00 incremental visit value, $0.14 ad cost).',
  }

  const quadrantCards = [
    {
      name: 'Persuadables',
      pct: dataset.quadrants.persuadables_pct,
      dotClass: 'bg-atelier-emerald',
      note: 'Target first — creates new sales',
    },
    {
      name: 'Sure Things',
      pct: dataset.quadrants.sure_things_pct,
      dotClass: 'bg-atelier-gold',
      note: 'Skip offer — buys anyway',
    },
    {
      name: 'Lost Causes',
      pct: dataset.quadrants.lost_causes_pct,
      dotClass: 'bg-[#C4BCB0]',
      note: 'Skip offer — won’t respond',
    },
    {
      name: 'Sleeping Dogs',
      pct: dataset.quadrants.sleeping_dogs_pct,
      dotClass: 'bg-atelier-terracotta',
      note: 'Hard-blocked — triggers churn',
    },
  ]

  const multiArmGrid = dataset.extra_meta?.multi_arm_grid as MultiArmGridPoint[] | undefined
  const activeMultiArm = useMemo(() => {
    if (!multiArmGrid || multiArmGrid.length === 0) return null
    return multiArmGrid.reduce((prev, curr) =>
      Math.abs(curr.budget_pct - budgetPct) < Math.abs(prev.budget_pct - budgetPct) ? curr : prev
    )
  }, [multiArmGrid, budgetPct])

  return (
    <section aria-label="Causal Profit Simulator Overview" className="space-y-5">
      {/* Compact Editorial Hero Strip */}
      <div className="flex flex-col justify-between gap-4 border-b border-atelier-border pb-4 md:flex-row md:items-end">
        <div className="max-w-2xl space-y-1">
          <p className="editorial-eyebrow">Decision Intelligence · {dataset.title}</p>
          <h1 className="font-display text-3xl font-normal tracking-tight text-atelier-obsidian sm:text-4xl">
            {'Target only '}
            <span className="italic text-atelier-gold-text">the Persuadables</span>
          </h1>
          <p className="text-xs leading-relaxed text-atelier-slate sm:text-sm">
            {datasetExplainer[dataset.dataset_id] ?? dataset.subtitle}
          </p>
        </div>

        <div className="flex shrink-0 items-center gap-7 border-t border-atelier-border pt-3 md:border-t-0 md:pt-0">
          <div>
            <div
              className={`font-body text-2xl font-medium tabular-nums sm:text-3xl ${
                dollarDeltaVsChurn >= 0 ? 'text-atelier-emerald' : 'text-atelier-terracotta'
              }`}
            >
              {formatDeltaDollars(dollarDeltaVsChurn)}
              {pctDeltaVsChurn !== null && Math.abs(pctDeltaVsChurn) >= 0.1 && (
                <span
                  className={`ml-1.5 text-sm font-normal ${
                    dollarDeltaVsChurn >= 0
                      ? 'text-atelier-emerald'
                      : 'text-atelier-terracotta'
                  }`}
                >
                  ({pctDeltaVsChurn > 0 ? '+' : ''}
                  {pctDeltaVsChurn.toFixed(1)}%)
                </span>
              )}
            </div>
            <div className="text-xs text-atelier-slate">Extra Profit vs. Predictive ML</div>
          </div>
          <div className="h-9 w-px bg-atelier-border" aria-hidden="true" />
          <div>
            <div className="font-body text-2xl font-medium tabular-nums text-atelier-obsidian sm:text-3xl">
              {wasteSavedPct}%
            </div>
            <div className="text-xs text-atelier-slate">Promo Spend Saved</div>
          </div>
        </div>
      </div>

      {/* Main Split Studio */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        {/* Left Cream Control Panel */}
        <aside className="rounded-xl border border-atelier-border bg-atelier-cream p-5 lg:col-span-4">
          <div className="space-y-4">
            <div className="flex items-center justify-between gap-2">
              <span className="editorial-eyebrow text-atelier-obsidian">
                Budget &amp; Offer Studio
              </span>
              <div className="flex items-center gap-2 text-xs tabular-nums">
                {isModified && (
                  <button
                    type="button"
                    onClick={() => {
                      setBudgetPct(defaultBudgetPct)
                      setOfferCost(dataset.default_offer_cost)
                    }}
                    className="cursor-pointer rounded border border-atelier-border bg-atelier-card px-2 py-0.5 text-[10px] font-medium uppercase tracking-wider text-atelier-obsidian hover:border-atelier-gold"
                  >
                    Reset
                  </button>
                )}
                <span className="text-atelier-slate">
                  Spend: ${activeSpendTotal.toLocaleString()}
                </span>
              </div>
            </div>

            {/* Budget Slider */}
            <div className="space-y-1.5">
              <div className="flex items-center justify-between text-xs sm:text-sm">
                <label htmlFor="budget-slider" className="font-medium text-atelier-obsidian">
                  Campaign Budget
                </label>
                <span className="font-semibold tabular-nums text-atelier-obsidian">
                  {budgetPct}%{' '}
                  <span className="font-normal text-atelier-slate">
                    ({activePoint?.targetedCount.toLocaleString()} users)
                  </span>
                </span>
              </div>
              <input
                id="budget-slider"
                type="range"
                min={5}
                max={100}
                step={5}
                value={budgetPct}
                onChange={(e) => setBudgetPct(Number(e.target.value))}
                className="atelier-slider"
              />
            </div>

            {/* Offer Cost Slider */}
            <div className="space-y-1.5">
              <div className="flex items-center justify-between text-xs sm:text-sm">
                <label htmlFor="cost-slider" className="font-medium text-atelier-obsidian">
                  Offer Cost / User
                </label>
                <span className="font-semibold tabular-nums text-atelier-obsidian">
                  ${offerCost.toFixed(2)}
                </span>
              </div>
              <input
                id="cost-slider"
                type="range"
                min={dataset.slider_config.min_cost}
                max={dataset.slider_config.max_cost}
                step={dataset.slider_config.step_cost}
                value={offerCost}
                onChange={(e) => setOfferCost(Number(e.target.value))}
                className="atelier-slider"
              />
            </div>

            {/* 3 Plain-English Strategy Cards */}
            <div className="space-y-2.5 pt-1">
              <div className="rounded-lg border-2 border-atelier-gold bg-atelier-card px-3.5 py-2.5 shadow-sm">
                <div className="flex items-center justify-between gap-2">
                  <div>
                    <div className="text-sm font-medium text-atelier-obsidian">
                      Smart Causal Targeting
                    </div>
                    <div className="text-[11px] text-atelier-slate">
                      {dataset.best_model_name} · Only offers that grow net profit
                    </div>
                  </div>
                  <div
                    className={`shrink-0 text-base font-semibold tabular-nums ${
                      causalRounded >= 0 ? 'text-atelier-emerald' : 'text-atelier-terracotta'
                    }`}
                  >
                    {formatSignedDollars(causalRounded)} Net
                  </div>
                </div>
              </div>

              <div className="rounded-lg border border-atelier-border bg-atelier-card px-3.5 py-2.5">
                <div className="flex items-center justify-between gap-2">
                  <div>
                    <div className="text-sm font-medium text-atelier-obsidian">
                      Standard Predictive ML
                    </div>
                    <div className="text-[11px] text-atelier-slate">
                      Targets frequent shoppers even without need
                    </div>
                  </div>
                  <div
                    className={`shrink-0 text-sm font-semibold tabular-nums ${
                      churnRounded >= 0 ? 'text-atelier-obsidian' : 'text-atelier-terracotta'
                    }`}
                  >
                    {formatSignedDollars(churnRounded)} Net
                  </div>
                </div>
              </div>

              <div className="rounded-lg border border-atelier-border bg-atelier-card px-3.5 py-2.5">
                <div className="flex items-center justify-between gap-2">
                  <div>
                    <div className="text-sm font-medium text-atelier-obsidian">
                      Send to Everyone (100%)
                    </div>
                    <div className="text-[11px] text-atelier-slate">
                      Blanket promotion without filtering
                    </div>
                  </div>
                  <div
                    className={`shrink-0 text-sm font-semibold tabular-nums ${
                      treatAllRounded >= 0 ? 'text-atelier-obsidian' : 'text-atelier-terracotta'
                    }`}
                  >
                    {formatSignedDollars(treatAllRounded)}
                  </div>
                </div>
              </div>
            </div>

            {activeMultiArm && (
              <div className="border-t border-atelier-border pt-3 text-xs text-atelier-slate">
                <div className="flex items-center justify-between font-medium uppercase tracking-[0.1em] text-atelier-obsidian">
                  <span>Audience Offer Split</span>
                  <span className="tabular-nums text-atelier-gold-text">
                    {activeMultiArm.budget_pct}% Tier (~$
                    {Math.round(activeMultiArm.budget_cap_usd).toLocaleString()} Cap)
                  </span>
                </div>
                <p className="mt-0.5 text-[11px]">
                  3-arm knapsack at ${dataset.default_offer_cost.toFixed(2)} base ($
                  {(dataset.default_offer_cost * 0.9).toFixed(2)} Men&apos;s / $
                  {(dataset.default_offer_cost * 1.1).toFixed(2)} Women&apos;s)
                  {Math.abs(offerCost - dataset.default_offer_cost) > 1e-6
                    ? ' — reset cost slider to re-sync.'
                    : '.'}
                </p>
                <div
                  className={`mt-2 grid grid-cols-3 gap-2 text-center tabular-nums transition-opacity ${
                    Math.abs(offerCost - dataset.default_offer_cost) > 1e-6 ? 'opacity-60' : ''
                  }`}
                >
                  <div className="rounded border border-atelier-border bg-atelier-card p-1.5">
                    <div className="font-semibold text-atelier-obsidian">
                      {activeMultiArm.assigned_womens_email.toLocaleString()}
                    </div>
                    <div className="text-[10px]">Women&apos;s</div>
                  </div>
                  <div className="rounded border border-atelier-border bg-atelier-card p-1.5">
                    <div className="font-semibold text-atelier-obsidian">
                      {activeMultiArm.assigned_mens_email.toLocaleString()}
                    </div>
                    <div className="text-[10px]">Men&apos;s</div>
                  </div>
                  <div className="rounded border border-atelier-border bg-atelier-card p-1.5">
                    <div className="font-semibold text-atelier-slate">
                      {activeMultiArm.holdout_no_email.toLocaleString()}
                    </div>
                    <div className="text-[10px]">Skip</div>
                  </div>
                </div>
              </div>
            )}

            <button
              type="button"
              onClick={onJumpToBenchmarks}
              className="flex w-full cursor-pointer items-center justify-center gap-2 rounded bg-atelier-obsidian px-4 py-2.5 text-xs font-medium uppercase tracking-[0.16em] text-atelier-alabaster transition-colors hover:bg-atelier-charcoal"
            >
              See Model Proof &amp; Targeting Rules
              <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
          </div>
        </aside>

        {/* Right Crisp White Chart & Above-the-Fold 4-Quadrant Strip */}
        <div className="flex flex-col justify-between gap-4 rounded-xl border border-atelier-border bg-atelier-card p-5 lg:col-span-8">
          <ProfitCurveChart
            points={series}
            activeBudgetPct={budgetPct}
            onSelectBudgetPct={setBudgetPct}
          />

          <div className="grid grid-cols-2 divide-y divide-atelier-border rounded-lg border border-atelier-border bg-atelier-alabaster sm:grid-cols-4 sm:divide-x sm:divide-y-0">
            {quadrantCards.map((q) => (
              <div key={q.name} className="px-3.5 py-2.5">
                <div className="text-[11px] font-medium text-atelier-slate">{q.name}</div>
                <div className="mt-0.5 flex items-center gap-2">
                  <span className="font-body text-lg font-semibold tabular-nums text-atelier-obsidian">
                    {q.pct}%
                  </span>
                  <span className={`h-2 w-2 rounded-full ${q.dotClass}`} aria-hidden="true" />
                </div>
                <div className="text-[11px] leading-tight text-atelier-slate">{q.note}</div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </section>
  )
}
