'use client'

import React, { useMemo, useState } from 'react'
import { ArrowRight } from 'lucide-react'
import type { DatasetSnapshot } from '@/types/snapshots'
import { ProfitCurveChart, type ProfitSeriesPoint } from '@/components/ProfitCurveChart'
import { formatSignedDollars } from '@/lib/format'

interface OverviewStudioProps {
  dataset: DatasetSnapshot
  onJumpToBenchmarks: () => void
}

export function OverviewStudio({ dataset, onJumpToBenchmarks }: OverviewStudioProps) {
  const [budgetPct, setBudgetPct] = useState<number>(35)
  const [offerCost, setOfferCost] = useState<number>(dataset.default_offer_cost)

  // Reset offer cost cleanly when dataset changes
  const [prevDatasetId, setPrevDatasetId] = useState<string>(dataset.dataset_id)
  if (dataset.dataset_id !== prevDatasetId) {
    setPrevDatasetId(dataset.dataset_id)
    setOfferCost(dataset.default_offer_cost)
    setBudgetPct(35)
  }

  const series: ProfitSeriesPoint[] = useMemo(() => {
    const nRows = dataset.n_rows
    const treatAllGross =
      dataset.budget_grid[dataset.budget_grid.length - 1]?.causal_gross_uplift ?? 0
    return dataset.budget_grid.map((pt) => {
      const k = pt.targeted_count
      const costTotal = offerCost * k
      return {
        budgetPct: pt.budget_pct,
        targetedCount: k,
        causalNet: pt.causal_gross_uplift - costTotal,
        churnNet: pt.churn_gross_uplift - costTotal,
        randomNet: treatAllGross * (k / nRows) - costTotal,
      }
    })
  }, [dataset, offerCost])

  const activePoint =
    series.find((s) => s.budgetPct === budgetPct) ?? series[Math.min(6, series.length - 1)]
  const treatAllPoint = series[series.length - 1]
  const treatAllNet = treatAllPoint?.causalNet ?? 0

  const liftVsChurnPct = useMemo(() => {
    if (!activePoint) return 0
    const denom = Math.max(100, Math.abs(activePoint.churnNet))
    return ((activePoint.causalNet - activePoint.churnNet) / denom) * 100
  }, [activePoint])

  const wasteSavedPct = 100 - budgetPct

  const datasetExplainer: Record<string, string> = {
    hillstrom:
      'Real experiment: 64,000 online shoppers randomized into Men Promo, Women Promo, or No Email (11 features, winsorized spend).',
    synthetic:
      'Controlled counterfactual benchmark: 12,000 customers with known individual lift, Sure Things, and negatively triggered Sleeping Dogs.',
    criteo:
      'Real ad-tech trial: 13.98M display ad sessions summarized out-of-core with DuckDB (180,000 stratified sample, 12 browsing features).',
  }

  const quadrantCards = [
    {
      name: 'Persuadables',
      pct: dataset.quadrants.persuadables_pct,
      dotClass: 'bg-atelier-emerald',
      note: 'Target first — generates real lift',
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
      note: 'Skip offer — unresponsive',
    },
    {
      name: 'Sleeping Dogs',
      pct: dataset.quadrants.sleeping_dogs_pct,
      dotClass: 'bg-atelier-terracotta',
      note: 'Hard blocked — offer causes churn',
    },
  ]

  const multiArm = dataset.extra_meta?.multi_arm_allocation as
    | {
        budget_cap_usd: number
        spent_usd: number
        assigned_mens_email: number
        assigned_womens_email: number
        holdout_no_email: number
      }
    | undefined

  return (
    <section aria-label="Causal Profit Simulator Overview" className="space-y-8">
      {/* Compact Editorial Hero Strip */}
      <div className="flex flex-col justify-between gap-6 border-b border-atelier-border pb-7 md:flex-row md:items-end">
        <div className="max-w-2xl space-y-2">
          <p className="editorial-eyebrow">Decision Intelligence · {dataset.title}</p>
          <h1 className="font-display text-4xl font-normal tracking-tight text-atelier-obsidian sm:text-5xl">
            {'Target only '}
            <span className="italic text-atelier-gold-text">the Persuadables</span>
          </h1>
          <p className="text-sm leading-relaxed text-atelier-slate">{dataset.subtitle}</p>
          <p className="text-xs text-atelier-charcoal/80">
            {datasetExplainer[dataset.dataset_id] ?? ''}
          </p>
        </div>

        <div className="flex shrink-0 items-center gap-8 border-t border-atelier-border pt-4 md:border-t-0 md:pt-0">
          <div>
            <div
              className={`font-body text-3xl font-medium tabular-nums ${
                liftVsChurnPct >= 0 ? 'text-atelier-emerald' : 'text-atelier-slate'
              }`}
            >
              {liftVsChurnPct >= 0 ? '+' : ''}
              {liftVsChurnPct.toFixed(1)}%
            </div>
            <div className="text-xs text-atelier-slate">Net Profit vs Churn ML</div>
          </div>
          <div className="h-10 w-px bg-atelier-border" aria-hidden="true" />
          <div>
            <div className="font-body text-3xl font-medium tabular-nums text-atelier-obsidian">
              {wasteSavedPct}%
            </div>
            <div className="text-xs text-atelier-slate">Offer Spend Eliminated</div>
          </div>
        </div>
      </div>

      {/* Main Split Studio */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Left Cream Control Panel */}
        <aside className="rounded-xl border border-atelier-border bg-atelier-cream p-6 lg:col-span-4">
          <div className="space-y-6">
            <div className="flex items-center justify-between">
              <span className="editorial-eyebrow text-atelier-obsidian">
                Budget &amp; Offer Studio
              </span>
              <span className="text-xs tabular-nums text-atelier-slate">
                n = {dataset.n_rows.toLocaleString()}
              </span>
            </div>

            {/* Budget Slider */}
            <div className="space-y-2">
              <div className="flex items-center justify-between text-sm">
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
            <div className="space-y-2">
              <div className="flex items-center justify-between text-sm">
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

            {/* 3 Strategy Comparison Cards */}
            <div className="space-y-3 pt-1">
              <div className="rounded-lg border-2 border-atelier-gold bg-atelier-card px-4 py-3.5 shadow-sm">
                <div className="flex items-center justify-between gap-2">
                  <div>
                    <div className="text-sm font-medium text-atelier-obsidian">
                      Causal Uplift Policy
                    </div>
                    <div className="text-[11px] text-atelier-slate">
                      Model: {dataset.best_model_name}
                    </div>
                  </div>
                  <div
                    className={`text-base font-semibold tabular-nums ${
                      (activePoint?.causalNet ?? 0) >= 0
                        ? 'text-atelier-emerald'
                        : 'text-atelier-terracotta'
                    }`}
                  >
                    {formatSignedDollars(activePoint?.causalNet ?? 0)} Net
                  </div>
                </div>
              </div>

              <div className="rounded-lg border border-atelier-border bg-atelier-card px-4 py-3.5">
                <div className="flex items-center justify-between gap-2">
                  <div>
                    <div className="text-sm font-medium text-atelier-obsidian">
                      Standard Churn ML
                    </div>
                    <div className="text-[11px] text-atelier-slate">
                      Targets high-propensity baseline
                    </div>
                  </div>
                  <div className="text-sm font-semibold tabular-nums text-atelier-obsidian">
                    {formatSignedDollars(activePoint?.churnNet ?? 0)} Net
                  </div>
                </div>
              </div>

              <div className="rounded-lg border border-atelier-border bg-atelier-card px-4 py-3.5">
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
                    className={`text-sm font-semibold tabular-nums ${
                      treatAllNet >= 0 ? 'text-atelier-obsidian' : 'text-atelier-terracotta'
                    }`}
                  >
                    {formatSignedDollars(treatAllNet)}
                  </div>
                </div>
              </div>
            </div>

            {multiArm && (
              <div className="border-t border-atelier-border pt-4 text-xs text-atelier-slate">
                <div className="mb-1.5 font-medium uppercase tracking-[0.12em] text-atelier-obsidian">
                  Multi-Arm Knapsack Split (${multiArm.budget_cap_usd.toLocaleString()} Cap)
                </div>
                <div className="grid grid-cols-3 gap-2 text-center tabular-nums">
                  <div className="rounded border border-atelier-border bg-atelier-card p-2">
                    <div className="font-semibold text-atelier-obsidian">
                      {multiArm.assigned_womens_email.toLocaleString()}
                    </div>
                    <div className="text-[10px]">Womens</div>
                  </div>
                  <div className="rounded border border-atelier-border bg-atelier-card p-2">
                    <div className="font-semibold text-atelier-obsidian">
                      {multiArm.assigned_mens_email.toLocaleString()}
                    </div>
                    <div className="text-[10px]">Mens</div>
                  </div>
                  <div className="rounded border border-atelier-border bg-atelier-card p-2">
                    <div className="font-semibold text-atelier-slate">
                      {multiArm.holdout_no_email.toLocaleString()}
                    </div>
                    <div className="text-[10px]">Holdout</div>
                  </div>
                </div>
              </div>
            )}

            <button
              type="button"
              onClick={onJumpToBenchmarks}
              className="flex w-full cursor-pointer items-center justify-center gap-2 rounded bg-atelier-obsidian px-4 py-3 text-xs font-medium uppercase tracking-[0.16em] text-atelier-alabaster transition-colors hover:bg-atelier-charcoal"
            >
              Inspect SQL Rules &amp; Model Proof
              <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
          </div>
        </aside>

        {/* Right Crisp White Chart & 4-Quadrant Card */}
        <div className="flex flex-col justify-between gap-6 rounded-xl border border-atelier-border bg-atelier-card p-6 lg:col-span-8">
          <ProfitCurveChart
            points={series}
            activeBudgetPct={budgetPct}
            onSelectBudgetPct={setBudgetPct}
          />

          {/* 4-Quadrant Strip directly below chart */}
          <div className="grid grid-cols-2 divide-y divide-atelier-border rounded-lg border border-atelier-border bg-atelier-alabaster sm:grid-cols-4 sm:divide-x sm:divide-y-0">
            {quadrantCards.map((q) => (
              <div key={q.name} className="p-3.5">
                <div className="text-xs text-atelier-slate">{q.name}</div>
                <div className="mt-1 flex items-center gap-2">
                  <span className="font-body text-xl font-semibold tabular-nums text-atelier-obsidian">
                    {q.pct}%
                  </span>
                  <span className={`h-2.5 w-2.5 rounded-full ${q.dotClass}`} aria-hidden="true" />
                </div>
                <div className="mt-0.5 text-[11px] leading-snug text-atelier-slate">{q.note}</div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </section>
  )
}
