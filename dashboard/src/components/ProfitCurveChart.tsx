'use client'

import React, { useMemo, useState } from 'react'
import { Table } from 'lucide-react'
import { formatDeltaDollars, formatSignedDollars } from '@/lib/format'

export interface ProfitSeriesPoint {
  budgetPct: number
  targetedCount: number
  causalNet: number
  churnNet: number
  randomNet: number
}

interface ProfitCurveChartProps {
  points: ProfitSeriesPoint[]
  activeBudgetPct: number
  onSelectBudgetPct: (pct: number) => void
}

function formatCurrency(val: number): string {
  const sign = val < 0 ? '-' : ''
  const abs = Math.abs(val)
  if (abs >= 1000) {
    return `${sign}$${(abs / 1000).toFixed(1)}k`
  }
  return `${sign}$${Math.round(abs)}`
}

function smoothPath(coords: Array<{ x: number; y: number }>): string {
  if (coords.length === 0) return ''
  if (coords.length === 1) return `M ${coords[0].x} ${coords[0].y}`
  let d = `M ${coords[0].x.toFixed(1)} ${coords[0].y.toFixed(1)}`
  for (let i = 0; i < coords.length - 1; i++) {
    const p0 = coords[Math.max(0, i - 1)]
    const p1 = coords[i]
    const p2 = coords[i + 1]
    const p3 = coords[Math.min(coords.length - 1, i + 2)]
    const cp1x = p1.x + (p2.x - p0.x) / 6
    const cp1y = p1.y + (p2.y - p0.y) / 6
    const cp2x = p2.x - (p3.x - p1.x) / 6
    const cp2y = p2.y - (p3.y - p1.y) / 6
    d += ` C ${cp1x.toFixed(1)} ${cp1y.toFixed(1)}, ${cp2x.toFixed(1)} ${cp2y.toFixed(1)}, ${p2.x.toFixed(1)} ${p2.y.toFixed(1)}`
  }
  return d
}

export function ProfitCurveChart({
  points,
  activeBudgetPct,
  onSelectBudgetPct,
}: ProfitCurveChartProps) {
  const [showTable, setShowTable] = useState(false)
  const [hoveredPct, setHoveredPct] = useState<number | null>(null)

  const chartData = useMemo(() => {
    const width = 680
    const height = 270
    const padL = 62
    const padR = 24
    const padT = 22
    const padB = 34
    const innerW = width - padL - padR
    const innerH = height - padT - padB

    const allVals = [0, ...points.flatMap((p) => [p.causalNet, p.churnNet])]
    const rawMin = Math.min(...allVals)
    const rawMax = Math.max(...allVals)
    const span = Math.max(100, rawMax - rawMin)
    const yMin = rawMin - span * 0.08
    const yMax = rawMax + span * 0.12

    const toX = (pct: number) => padL + (pct / 100) * innerW
    const toY = (val: number) => padT + ((yMax - val) / (yMax - yMin)) * innerH

    const fullCausal = [{ x: toX(0), y: toY(0) }, ...points.map((p) => ({ x: toX(p.budgetPct), y: toY(p.causalNet) }))]
    const fullChurn = [{ x: toX(0), y: toY(0) }, ...points.map((p) => ({ x: toX(p.budgetPct), y: toY(p.churnNet) }))]

    const gridTicks = Array.from({ length: 5 }, (_, idx) => {
      const val = yMin + ((yMax - yMin) * idx) / 4
      return { val, y: toY(val) }
    })

    const displayPct = hoveredPct ?? activeBudgetPct
    const activePt =
      points.reduce((prev, curr) =>
        Math.abs(curr.budgetPct - displayPct) < Math.abs(prev.budgetPct - displayPct) ? curr : prev
      ) ?? points[0]

    return {
      width,
      height,
      padL,
      padR,
      padT,
      padB,
      zeroY: toY(0),
      causalPath: smoothPath(fullCausal),
      churnPath: smoothPath(fullChurn),
      gridTicks,
      markerX: toX(activePt.budgetPct),
      markerY: toY(activePt.causalNet),
      activePt,
      xTicks: [0, 20, 35, 50, 75, 100].map((pct) => ({ pct, x: toX(pct) })),
      toX,
      toY,
    }
  }, [points, activeBudgetPct, hoveredPct])

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="font-body text-base font-medium text-atelier-obsidian">
            Incremental Net Profit vs. Budget %
          </h2>
          <p className="text-xs text-atelier-slate">
            Click or scrub along the curve to inspect expected net profit vs. standard churn ML.
          </p>
        </div>
        <div className="flex items-center gap-4 text-xs text-atelier-slate">
          <span className="inline-flex items-center gap-2 font-medium text-atelier-obsidian">
            <span className="inline-block h-0.5 w-5 bg-atelier-gold" aria-hidden="true" />
            Causal Uplift
          </span>
          <span className="inline-flex items-center gap-2">
            <span
              className="inline-block h-0 w-5 border-t-2 border-dashed border-atelier-slate"
              aria-hidden="true"
            />
            Churn Baseline
          </span>
          <button
            type="button"
            onClick={() => setShowTable((prev) => !prev)}
            className="inline-flex cursor-pointer items-center gap-1 rounded border border-atelier-border px-2 py-1 text-[11px] font-medium text-atelier-charcoal transition-colors hover:bg-atelier-cream"
            aria-expanded={showTable}
          >
            <Table className="h-3.5 w-3.5" aria-hidden="true" />
            {showTable ? 'Hide Data' : 'Data Table'}
          </button>
        </div>
      </div>

      <div className="relative">
        <svg
          viewBox={`0 0 ${chartData.width} ${chartData.height}`}
          className="h-auto w-full overflow-visible"
          role="img"
          aria-label={`Net profit curve comparing Causal Uplift (${formatCurrency(chartData.activePt.causalNet)} at ${chartData.activePt.budgetPct}% budget) against Churn ML (${formatCurrency(chartData.activePt.churnNet)})`}
          onMouseLeave={() => setHoveredPct(null)}
        >
          {/* Horizontal gridlines */}
          {chartData.gridTicks.map((t, i) => (
            <g key={i}>
              <line
                x1={chartData.padL}
                x2={chartData.width - chartData.padR}
                y1={t.y}
                y2={t.y}
                stroke="#EAE6DF"
                strokeWidth={1}
              />
              <text
                x={chartData.padL - 10}
                y={t.y + 4}
                textAnchor="end"
                className="fill-atelier-slate font-body text-[11px] tabular-nums"
              >
                {formatCurrency(t.val)}
              </text>
            </g>
          ))}

          {/* Break-even $0 line */}
          {chartData.zeroY >= chartData.padT && chartData.zeroY <= chartData.height - chartData.padB && (
            <line
              x1={chartData.padL}
              x2={chartData.width - chartData.padR}
              y1={chartData.zeroY}
              y2={chartData.zeroY}
              stroke="#D3CCC0"
              strokeWidth={1.25}
            />
          )}

          {/* Churn baseline dashed line */}
          <path
            d={chartData.churnPath}
            fill="none"
            stroke="#595959"
            strokeWidth={2}
            strokeDasharray="5 4"
          />

          {/* Primary Causal Uplift solid gold curve */}
          <path
            d={chartData.causalPath}
            fill="none"
            stroke="#C9A84C"
            strokeWidth={2.75}
            strokeLinecap="round"
          />

          {/* Vertical marker line at active/hovered budget */}
          <line
            x1={chartData.markerX}
            x2={chartData.markerX}
            y1={chartData.padT}
            y2={chartData.height - chartData.padB}
            stroke="#8A6D1B"
            strokeWidth={1.5}
            strokeDasharray="3 4"
          />

          {/* Interactive hit targets across all 20 percentiles */}
          {points.map((pt) => {
            const x = chartData.toX(pt.budgetPct)
            const y = chartData.toY(pt.causalNet)
            const isSelected = pt.budgetPct === chartData.activePt.budgetPct
            return (
              <g
                key={pt.budgetPct}
                className="cursor-pointer"
                onMouseEnter={() => setHoveredPct(pt.budgetPct)}
                onClick={() => onSelectBudgetPct(pt.budgetPct)}
              >
                <rect
                  x={x - 12}
                  y={chartData.padT}
                  width={24}
                  height={chartData.height - chartData.padT - chartData.padB}
                  fill="transparent"
                />
                {isSelected && (
                  <>
                    <circle
                      cx={x}
                      cy={y}
                      r={6}
                      fill="#C9A84C"
                      stroke="#FFFFFF"
                      strokeWidth={2.5}
                    />
                    <g
                      transform={`translate(${Math.min(chartData.width - 170, Math.max(chartData.padL + 8, x - 68))}, ${Math.max(chartData.padT + 4, y - 34)})`}
                    >
                      <rect
                        width={150}
                        height={24}
                        rx={4}
                        fill="#0A0A0A"
                      />
                      <text
                        x={75}
                        y={16}
                        textAnchor="middle"
                        className="fill-atelier-alabaster font-body text-[11px] font-medium tabular-nums"
                      >
                        {pt.budgetPct}% · {formatCurrency(pt.causalNet)} Net
                      </text>
                    </g>
                  </>
                )}
              </g>
            )
          })}

          {/* X-axis tick labels */}
          {chartData.xTicks.map((t) => (
            <text
              key={t.pct}
              x={t.x}
              y={chartData.height - 10}
              textAnchor="middle"
              className={`font-body text-[11px] tabular-nums ${
                t.pct === chartData.activePt.budgetPct
                  ? 'fill-atelier-obsidian font-semibold'
                  : 'fill-atelier-slate'
              }`}
            >
              {t.pct}%
            </text>
          ))}
        </svg>
      </div>

      {showTable && (
        <div className="max-h-52 overflow-y-auto rounded-lg border border-atelier-border bg-atelier-alabaster p-3">
          <table className="w-full text-left text-xs tabular-nums">
            <thead>
              <tr className="border-b border-atelier-border text-atelier-slate">
                <th className="py-1.5 pr-3 font-medium">Budget %</th>
                <th className="py-1.5 pr-3 font-medium">Targeted</th>
                <th className="py-1.5 pr-3 font-medium">Causal Net ($)</th>
                <th className="py-1.5 pr-3 font-medium">Churn ML ($)</th>
                <th className="py-1.5 font-medium">Advantage ($)</th>
              </tr>
            </thead>
            <tbody>
              {points.map((p) => (
                <tr
                  key={p.budgetPct}
                  className={`border-b border-atelier-border/60 ${
                    p.budgetPct === activeBudgetPct ? 'bg-atelier-cream font-medium' : ''
                  }`}
                >
                  <td className="py-1 pr-3">{p.budgetPct}%</td>
                  <td className="py-1 pr-3">{p.targetedCount.toLocaleString()}</td>
                  <td className="py-1 pr-3 text-atelier-emerald">
                    {formatSignedDollars(p.causalNet)}
                  </td>
                  <td className="py-1 pr-3">{formatSignedDollars(p.churnNet)}</td>
                  <td
                    className={`py-1 ${
                      p.causalNet - p.churnNet >= 0
                        ? 'text-atelier-gold-text'
                        : 'text-atelier-terracotta'
                    }`}
                  >
                    {formatDeltaDollars(p.causalNet - p.churnNet)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}
