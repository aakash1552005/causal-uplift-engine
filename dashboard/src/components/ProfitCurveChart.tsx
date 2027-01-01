'use client'

import React, { useMemo, useState } from 'react'
import { Sparkles, Table } from 'lucide-react'
import { formatDeltaDollars, formatSignedDollars } from '@/lib/format'

export interface ProfitSeriesPoint {
  budgetPct: number
  targetedCount: number
  causalNet: number
  causalCiLow: number
  causalCiHigh: number
  churnNet: number
  randomNet: number
}

interface ProfitCurveChartProps {
  points: ProfitSeriesPoint[]
  activeBudgetPct: number
  onSelectBudgetPct: (pct: number) => void
}

function formatAxisTick(val: number): string {
  if (Math.abs(val) < 0.5) return '$0'
  const sign = val < 0 ? '-$' : '$'
  const abs = Math.abs(val)
  if (abs >= 1000) {
    const k = abs / 1000
    return Number.isInteger(k) ? `${sign}${k}k` : `${sign}${k.toFixed(1)}k`
  }
  return `${sign}${Math.round(abs)}`
}

function buildNiceTicks(rawMin: number, rawMax: number): { ticks: number[]; yMin: number; yMax: number } {
  const minWithZero = Math.min(0, rawMin)
  const maxWithZero = Math.max(0, rawMax)
  const rawSpan = Math.max(400, maxWithZero - minWithZero)
  const roughStep = rawSpan / 4
  const magnitude = 10 ** Math.floor(Math.log10(roughStep))
  const residual = roughStep / magnitude
  const cleanMul = residual <= 1 ? 1 : residual <= 2 ? 2 : residual <= 2.5 ? 2.5 : residual <= 5 ? 5 : 10
  const step = Math.max(200, cleanMul * magnitude)

  const yMin = Math.floor(minWithZero / step) * step
  const yMax = Math.ceil(maxWithZero / step) * step
  const ticks: number[] = []
  for (let v = yMin; v <= yMax + step * 0.01; v += step) {
    ticks.push(Math.round(v))
  }
  return { ticks, yMin, yMax }
}

function buildSplineCommands(coords: Array<{ x: number; y: number }>, reverse = false): string {
  const pts = reverse ? [...coords].reverse() : coords
  if (pts.length === 0) return ''
  let d = ''
  for (let i = 0; i < pts.length - 1; i++) {
    const p0 = pts[Math.max(0, i - 1)]
    const p1 = pts[i]
    const p2 = pts[i + 1]
    const p3 = pts[Math.min(pts.length - 1, i + 2)]
    const cp1x = p1.x + (p2.x - p0.x) / 6
    const cp1y = p1.y + (p2.y - p0.y) / 6
    const cp2x = p2.x - (p3.x - p1.x) / 6
    const cp2y = p2.y - (p3.y - p1.y) / 6
    d += ` C ${cp1x.toFixed(1)} ${cp1y.toFixed(1)}, ${cp2x.toFixed(1)} ${cp2y.toFixed(1)}, ${p2.x.toFixed(1)} ${p2.y.toFixed(1)}`
  }
  return d
}

function smoothPath(coords: Array<{ x: number; y: number }>): string {
  if (coords.length === 0) return ''
  if (coords.length === 1) return `M ${coords[0].x} ${coords[0].y}`
  return `M ${coords[0].x.toFixed(1)} ${coords[0].y.toFixed(1)}${buildSplineCommands(coords)}`
}

function buildSmoothBandPath(
  upperCoords: Array<{ x: number; y: number }>,
  lowerCoords: Array<{ x: number; y: number }>
): string {
  if (upperCoords.length === 0 || lowerCoords.length === 0) return ''
  const upperCmds = buildSplineCommands(upperCoords, false)
  const lowerReversed = [...lowerCoords].reverse()
  const lowerCmds = buildSplineCommands(lowerReversed, false)
  const uStart = upperCoords[0]
  const lStart = lowerReversed[0]
  return `M ${uStart.x.toFixed(1)} ${uStart.y.toFixed(1)}${upperCmds} L ${lStart.x.toFixed(1)} ${lStart.y.toFixed(1)}${lowerCmds} Z`
}

export function ProfitCurveChart({
  points,
  activeBudgetPct,
  onSelectBudgetPct,
}: ProfitCurveChartProps) {
  const [showTable, setShowTable] = useState(false)
  const [showBand, setShowBand] = useState(true)
  const [hoveredPct, setHoveredPct] = useState<number | null>(null)

  const peakPt = useMemo(
    () => points.reduce((best, curr) => (curr.causalNet > best.causalNet ? curr : best), points[0]),
    [points]
  )

  const chartData = useMemo(() => {
    const width = 680
    const height = 246
    const padL = 56
    const padR = 26
    const padT = 26
    const padB = 30
    const innerW = width - padL - padR
    const innerH = height - padT - padB

    const allVals = [
      0,
      ...points.flatMap((p) =>
        showBand ? [p.causalCiLow, p.causalCiHigh, p.churnNet] : [p.causalNet, p.churnNet]
      ),
    ]
    const { ticks, yMin, yMax } = buildNiceTicks(Math.min(...allVals), Math.max(...allVals))

    const toX = (pct: number) => padL + (pct / 100) * innerW
    const toY = (val: number) => padT + ((yMax - val) / Math.max(1, yMax - yMin)) * innerH

    const fullCausal = [
      { x: toX(0), y: toY(0) },
      ...points.map((p) => ({ x: toX(p.budgetPct), y: toY(p.causalNet) })),
    ]
    const fullChurn = [
      { x: toX(0), y: toY(0) },
      ...points.map((p) => ({ x: toX(p.budgetPct), y: toY(p.churnNet) })),
    ]

    const upperCoords = [
      { x: toX(0), y: toY(0) },
      ...points.map((p) => ({ x: toX(p.budgetPct), y: toY(p.causalCiHigh) })),
    ]
    const lowerCoords = [
      { x: toX(0), y: toY(0) },
      ...points.map((p) => ({ x: toX(p.budgetPct), y: toY(p.causalCiLow) })),
    ]
    const bandPath = buildSmoothBandPath(upperCoords, lowerCoords)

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
      bandPath,
      gridTicks: ticks.map((val) => ({ val, y: toY(val) })),
      markerX: toX(activePt.budgetPct),
      markerY: toY(activePt.causalNet),
      peakX: toX(peakPt.budgetPct),
      peakY: toY(peakPt.causalNet),
      activePt,
      xTicks: [0, 25, 50, 75, 100].map((pct) => ({ pct, x: toX(pct) })),
      toX,
      toY,
    }
  }, [points, activeBudgetPct, hoveredPct, peakPt, showBand])

  return (
    <div className="space-y-2.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="font-body text-base font-medium text-atelier-obsidian">
            Incremental Net Profit vs. Budget %
          </h2>
          <p className="text-xs text-atelier-slate">
            Click curve or scrub to compare targeting depth; dashed horizontal marks $0 breakeven.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5 text-xs text-atelier-slate">
          <span className="inline-flex items-center gap-1.5 font-medium text-atelier-obsidian">
            <span className="inline-block h-0.5 w-4 bg-atelier-gold" aria-hidden="true" />
            Causal
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span
              className="inline-block h-0 w-4 border-t-2 border-dashed border-atelier-slate"
              aria-hidden="true"
            />
            Churn ML
          </span>
          <button
            type="button"
            onClick={() => setShowBand((b) => !b)}
            className={`cursor-pointer rounded border px-2 py-0.5 text-[11px] font-medium transition-colors ${
              showBand
                ? 'border-atelier-gold/70 bg-atelier-cream text-atelier-obsidian'
                : 'border-atelier-border text-atelier-slate hover:bg-atelier-alabaster'
            }`}
            aria-pressed={showBand}
          >
            95% CI Band
          </button>
          <button
            type="button"
            onClick={() => onSelectBudgetPct(peakPt.budgetPct)}
            className="inline-flex cursor-pointer items-center gap-1 rounded border border-atelier-emerald/40 bg-atelier-emerald-tint px-2 py-0.5 text-[11px] font-semibold text-atelier-emerald transition-colors hover:bg-atelier-emerald hover:text-atelier-alabaster"
            title="Snap slider to maximum profit budget"
          >
            <Sparkles className="h-3 w-3" aria-hidden="true" />
            Peak: {peakPt.budgetPct}% ({formatSignedDollars(peakPt.causalNet)})
          </button>
          <button
            type="button"
            onClick={() => setShowTable((prev) => !prev)}
            className="inline-flex cursor-pointer items-center gap-1 rounded border border-atelier-border px-2 py-0.5 text-[11px] font-medium text-atelier-charcoal transition-colors hover:bg-atelier-cream"
            aria-expanded={showTable}
          >
            <Table className="h-3 w-3" aria-hidden="true" />
            {showTable ? 'Hide Data' : 'Data Table'}
          </button>
        </div>
      </div>

      <div className="relative">
        <svg
          viewBox={`0 0 ${chartData.width} ${chartData.height}`}
          className="h-auto w-full overflow-visible"
          role="img"
          aria-label={`Net profit curve comparing Causal Uplift (${formatSignedDollars(chartData.activePt.causalNet)} Net at ${chartData.activePt.budgetPct}% budget) against Churn ML (${formatSignedDollars(chartData.activePt.churnNet)} Net)`}
          onMouseLeave={() => setHoveredPct(null)}
        >
          {/* Clean Horizontal Gridlines */}
          {chartData.gridTicks.map((t) => (
            <g key={t.val}>
              <line
                x1={chartData.padL}
                x2={chartData.width - chartData.padR}
                y1={t.y}
                y2={t.y}
                stroke={t.val === 0 ? '#A89F91' : '#EAE6DF'}
                strokeWidth={t.val === 0 ? 1.4 : 1}
                strokeDasharray={t.val === 0 ? '4 4' : undefined}
              />
              <text
                x={chartData.padL - 8}
                y={t.y + 4}
                textAnchor="end"
                className={`font-body text-[11px] tabular-nums ${
                  t.val === 0 ? 'fill-atelier-obsidian font-semibold' : 'fill-atelier-slate'
                }`}
              >
                {formatAxisTick(t.val)}
              </text>
            </g>
          ))}

          {chartData.zeroY >= chartData.padT && chartData.zeroY <= chartData.height - chartData.padB && (
            <text
              x={chartData.width - chartData.padR}
              y={chartData.zeroY - 5}
              textAnchor="end"
              className="fill-atelier-slate font-body text-[10px] font-medium"
            >
              $0 Breakeven
            </text>
          )}

          {/* Shaded 95% Confidence Band */}
          {showBand && <path d={chartData.bandPath} fill="#C9A84C" fillOpacity={0.14} />}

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

          {/* Subtle Peak marker when active slider differs from peak */}
          {peakPt.budgetPct !== chartData.activePt.budgetPct && (
            <g>
              <line
                x1={chartData.peakX}
                x2={chartData.peakX}
                y1={chartData.peakY}
                y2={chartData.height - chartData.padB}
                stroke="#1B6148"
                strokeWidth={1}
                strokeDasharray="2 3"
                opacity={0.55}
              />
              <circle
                cx={chartData.peakX}
                cy={chartData.peakY}
                r={4.5}
                fill="#FFFFFF"
                stroke="#1B6148"
                strokeWidth={2}
              />
            </g>
          )}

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

          {/* Interactive hit targets */}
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
                {isSelected && (() => {
                  const tooltipLabel = `${pt.budgetPct}% · ${formatSignedDollars(pt.causalNet)} Net`
                  const boxW = Math.max(148, Math.round(tooltipLabel.length * 6.8 + 24))
                  const tipX = Math.min(
                    chartData.width - boxW - 4,
                    Math.max(chartData.padL + 4, x - boxW / 2)
                  )
                  const tipY = Math.min(
                    chartData.height - chartData.padB - 28,
                    Math.max(4, y - 32)
                  )
                  return (
                    <>
                      <circle
                        cx={x}
                        cy={y}
                        r={6}
                        fill="#C9A84C"
                        stroke="#FFFFFF"
                        strokeWidth={2.5}
                      />
                      <g transform={`translate(${tipX}, ${tipY})`}>
                        <rect width={boxW} height={24} rx={4} fill="#0A0A0A" />
                        <text
                          x={boxW / 2}
                          y={16}
                          textAnchor="middle"
                          className="fill-atelier-alabaster font-body text-[11px] font-medium tabular-nums"
                        >
                          {tooltipLabel}
                        </text>
                      </g>
                    </>
                  )
                })()}
              </g>
            )
          })}

          {/* X-axis tick labels */}
          {chartData.xTicks.map((t) => (
            <text
              key={t.pct}
              x={t.x}
              y={chartData.height - 8}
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
                <th className="py-1.5 pr-3 font-medium">95% CI ($)</th>
                <th className="py-1.5 pr-3 font-medium">Churn ML ($)</th>
                <th className="py-1.5 font-medium">Lift ($)</th>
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
                  <td className="py-1 pr-3 text-atelier-slate">
                    [{formatSignedDollars(p.causalCiLow)}, {formatSignedDollars(p.causalCiHigh)}]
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
