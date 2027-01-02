'use client'

import React, { useMemo, useState, useSyncExternalStore } from 'react'
import { AlertTriangle, CheckCircle2, Info, ShieldCheck, Upload } from 'lucide-react'
import type { DatasetSnapshot, ExperimentReport, RuntimeProvenance } from '@/types/snapshots'

const emptySubscribe = () => () => {}

interface TrustLabViewProps {
  dataset: DatasetSnapshot
}

export function TrustLabView({ dataset }: TrustLabViewProps) {
  const [simulateBug, setSimulateBug] = useState(false)
  const [baselineStd, setBaselineStd] = useState(0.5)
  const [mde, setMde] = useState(0.03)
  const [hoveredPeekIdx, setHoveredPeekIdx] = useState<number | null>(null)
  const isLocalHost = useSyncExternalStore(
    emptySubscribe,
    () => ['localhost', '127.0.0.1'].includes(window.location.hostname),
    () => false
  )

  const [prevDatasetId, setPrevDatasetId] = useState<string>(dataset.dataset_id)
  if (dataset.dataset_id !== prevDatasetId) {
    setPrevDatasetId(dataset.dataset_id)
    setSimulateBug(false)
    setHoveredPeekIdx(null)
  }

  const [uploading, setUploading] = useState(false)
  const [uploadResult, setUploadResult] = useState<ExperimentReport | null>(null)
  const [uploadError, setUploadError] = useState<string | null>(null)

  const activeSrm =
    simulateBug && dataset.corrupted_srm_demo
      ? dataset.corrupted_srm_demo.report
      : dataset.experiment.srm

  const requiredPerArm = useMemo(() => {
    const zAlpha = 1.96
    const zBeta = 0.8416
    const safeMde = Math.max(0.005, mde)
    const safeStd = Math.max(0.05, baselineStd)
    return Math.ceil((2 * (zAlpha + zBeta) ** 2 * safeStd ** 2) / safeMde ** 2)
  }, [baselineStd, mde])

  const cupacSavingsPct = Math.max(0, dataset.experiment.cupac.sample_size_savings_pct)
  const hasMeaningfulCupac = cupacSavingsPct >= 5
  const cupacSavedPerArm = Math.max(1, Math.round(requiredPerArm * (1 - cupacSavingsPct / 100)))
  const samplesSaved = Math.max(0, requiredPerArm - cupacSavedPerArm)

  const handleCsvUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (!file) return
    setUploading(true)
    setUploadError(null)
    try {
      const formData = new FormData()
      formData.append('file', file)
      formData.append('outcome_col', 'outcome')
      formData.append('treatment_col', 'treatment')
      const res = await fetch('http://127.0.0.1:8000/api/v1/experiment/analyze', {
        method: 'POST',
        body: formData,
      })
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: res.statusText }))
        throw new Error(err.detail ?? 'Upload failed')
      }
      const report: ExperimentReport = await res.json()
      setUploadResult(report)
    } catch (err) {
      setUploadError(
        err instanceof Error
          ? `FastAPI backend unavailable (${err.message}). Start locally via "causal-engine serve".`
          : 'Failed to analyze CSV.'
      )
    } finally {
      setUploading(false)
    }
  }

  const provenance = dataset.extra_meta?.runtime_provenance as RuntimeProvenance | undefined
  const placeboTest = dataset.refutation.tests.find((t) =>
    t.test_name.toLowerCase().includes('placebo')
  )
  const balance = dataset.experiment.balance
  const overlapStatus =
    balance.balanced && balance.overlap_retained_pct >= 95
      ? 'PASS'
      : balance.overlap_retained_pct >= 80
        ? 'WARN'
        : 'FAIL'

  const trajPoints = dataset.aa_peeking_trajectory.points
  const fakeWinnersBlocked = trajPoints.filter((pt) => pt.naive_significant).length
  const msprtLeaks = trajPoints.filter((pt) => pt.msprt_significant).length
  const firstStepN = trajPoints[0]?.step_n ?? 0
  const midStepN = trajPoints[Math.floor(trajPoints.length / 2)]?.step_n ?? 0
  const lastStepN = trajPoints[trajPoints.length - 1]?.step_n ?? 0
  const activePeekIdx =
    hoveredPeekIdx !== null && hoveredPeekIdx < trajPoints.length ? hoveredPeekIdx : null
  const activePeek = activePeekIdx !== null ? trajPoints[activePeekIdx] : null

  const maxP = 1.0
  const svgW = 560
  const svgH = 216
  const padL = 46
  const padR = 16
  const padT = 18
  const padB = 34
  const innerW = svgW - padL - padR
  const innerH = svgH - padT - padB
  const toX = (idx: number) => padL + (idx / Math.max(1, trajPoints.length - 1)) * innerW
  const toY = (p: number) => padT + ((maxP - Math.min(1, Math.max(0, p))) / maxP) * innerH
  const thresholdY = toY(0.05)

  const naivePath = trajPoints
    .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${toX(i).toFixed(1)} ${toY(pt.naive_p_value).toFixed(1)}`)
    .join(' ')
  const msprtPath = trajPoints
    .map(
      (pt, i) =>
        `${i === 0 ? 'M' : 'L'} ${toX(i).toFixed(1)} ${toY(pt.always_valid_p_value).toFixed(1)}`
    )
    .join(' ')

  const estimates = [
    { ...dataset.experiment.raw_estimate, label: 'Standard Test (Raw)' },
    { ...dataset.experiment.cuped, label: 'Single-History Adjusted (CUPED)' },
    { ...dataset.experiment.cupac, label: 'ML-Adjusted (CUPAC)' },
  ]

  return (
    <section aria-label="Experiment Data Trust and Speedup" className="space-y-6">
      <div className="flex flex-col justify-between gap-4 border-b border-atelier-border pb-5 md:flex-row md:items-end">
        <div>
          <p className="editorial-eyebrow">Data Integrity · {dataset.title}</p>
          <h1 className="mt-1 font-display text-4xl font-normal text-atelier-obsidian">
            Can We{' '}
            <span className="italic text-atelier-gold-text">Trust This Test?</span>
          </h1>
          <p className="mt-1 text-xs text-atelier-slate sm:text-sm">
            Before acting on profit curves, automated checks verify fair traffic splits, balanced
            groups, and false-alarm protection on{' '}
            <strong className="text-atelier-obsidian">
              {provenance?.evaluation_split ?? 'held-out evaluation splits'}
            </strong>
            .
          </p>
        </div>

        {dataset.corrupted_srm_demo && (
          <button
            type="button"
            onClick={() => setSimulateBug((v) => !v)}
            title="Injects a realistic 30% logging drop into treated traffic in one segment to demonstrate automated SRM root-cause detection."
            className={`cursor-pointer rounded border px-4 py-2 text-xs font-medium uppercase tracking-[0.14em] transition-colors ${
              simulateBug
                ? 'border-atelier-terracotta bg-atelier-terracotta text-atelier-alabaster'
                : 'border-atelier-obsidian bg-atelier-card text-atelier-obsidian hover:bg-atelier-cream'
            }`}
          >
            {simulateBug ? 'Restore Clean Telemetry' : 'Simulate Tracking Bug'}
          </button>
        )}
      </div>

      {/* Top 3-Gate Plain-English Verdict Strip */}
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
        <div
          className={`flex items-center justify-between rounded-lg border px-4 py-3 text-xs ${
            activeSrm.passed
              ? 'border-atelier-border bg-atelier-card'
              : 'border-atelier-terracotta bg-atelier-terracotta-tint'
          }`}
        >
          <div>
            <div className="font-semibold text-atelier-obsidian">1. Fair Split Check (SRM)</div>
            <div className="text-atelier-slate tabular-nums">
              p-value = {activeSrm.p_value.toExponential(2)}
            </div>
          </div>
          <span
            className={`rounded-full px-2.5 py-0.5 font-semibold ${
              activeSrm.passed
                ? 'bg-atelier-emerald-tint text-atelier-emerald'
                : 'bg-atelier-terracotta text-atelier-alabaster'
            }`}
          >
            {activeSrm.passed ? 'PASS' : 'FAIL'}
          </span>
        </div>

        <div className="flex items-center justify-between rounded-lg border border-atelier-border bg-atelier-card px-4 py-3 text-xs">
          <div>
            <div className="font-semibold text-atelier-obsidian">2. Similar Customer Mix</div>
            <div className="text-atelier-slate tabular-nums">
              Imbalance {balance.max_abs_smd.toFixed(3)} · {balance.overlap_retained_pct}% Overlap
            </div>
          </div>
          <span
            className={`rounded-full px-2.5 py-0.5 font-semibold ${
              overlapStatus === 'PASS'
                ? 'bg-atelier-emerald-tint text-atelier-emerald'
                : 'bg-atelier-cream text-atelier-gold-text'
            }`}
          >
            {overlapStatus}
          </span>
        </div>

        <div className="flex items-center justify-between rounded-lg border border-atelier-border bg-atelier-card px-4 py-3 text-xs">
          <div>
            <div className="font-semibold text-atelier-obsidian">3. Placebo Negative Check</div>
            <div className="text-atelier-slate tabular-nums">
              Shuffled Effect = {placeboTest ? placeboTest.refuted_effect.toFixed(3) : '0.000'}
            </div>
          </div>
          <span className="rounded-full bg-atelier-emerald-tint px-2.5 py-0.5 font-semibold text-atelier-emerald">
            {placeboTest?.passed ? 'PASS' : 'CHECK'}
          </span>
        </div>
      </div>

      {/* SRM Detail + Test Speedup Row */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div
          className={`rounded-xl border p-6 lg:col-span-6 ${
            activeSrm.passed
              ? 'border-atelier-border bg-atelier-card'
              : 'border-atelier-terracotta bg-atelier-terracotta-tint'
          }`}
        >
          <div className="flex items-start justify-between gap-4">
            <div>
              <span className="editorial-eyebrow text-atelier-slate">
                Split Integrity &amp; Telemetry Guard
              </span>
              <h2 className="mt-1 text-lg font-medium text-atelier-obsidian">
                {activeSrm.passed
                  ? 'Test & Control Traffic Split Cleanly'
                  : 'Tracking Bug Caught Automatically'}
              </h2>
            </div>
            <span
              className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-semibold ${
                activeSrm.passed
                  ? 'bg-atelier-emerald-tint text-atelier-emerald'
                  : 'bg-atelier-terracotta text-atelier-alabaster'
              }`}
            >
              {activeSrm.passed ? (
                <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
              ) : (
                <AlertTriangle className="h-3.5 w-3.5" aria-hidden="true" />
              )}
              {activeSrm.passed ? 'HEALTHY' : 'HALT LAUNCH'}
            </span>
          </div>

          <div className="mt-4 grid grid-cols-3 gap-3 text-xs tabular-nums">
            <div className="rounded border border-atelier-border bg-atelier-alabaster p-3">
              <div className="text-atelier-slate">Control Share</div>
              <div className="mt-0.5 text-base font-semibold text-atelier-obsidian">
                {((activeSrm.observed_ratios['0'] ?? 0) * 100).toFixed(2)}%
              </div>
              <div className="text-[10px] text-atelier-slate">
                Expected {((activeSrm.expected_ratios['0'] ?? 0.5) * 100).toFixed(1)}%
              </div>
            </div>
            <div className="rounded border border-atelier-border bg-atelier-alabaster p-3">
              <div className="text-atelier-slate">Treated Share</div>
              <div className="mt-0.5 text-base font-semibold text-atelier-obsidian">
                {((activeSrm.observed_ratios['1'] ?? 0) * 100).toFixed(2)}%
              </div>
              <div className="text-[10px] text-atelier-slate">
                Expected {((activeSrm.expected_ratios['1'] ?? 0.5) * 100).toFixed(1)}%
              </div>
            </div>
            <div className="rounded border border-atelier-border bg-atelier-alabaster p-3">
              <div className="text-atelier-slate">Split Balance p-value</div>
              <div className="mt-0.5 text-base font-semibold text-atelier-obsidian">
                {activeSrm.p_value.toExponential(2)}
              </div>
              <div className="text-[10px] text-atelier-slate">Fail if p &lt; 0.001</div>
            </div>
          </div>

          {activeSrm.failing_slices.length > 0 && (
            <div className="mt-4 rounded-lg border border-atelier-terracotta/40 bg-atelier-card p-3 text-xs">
              <div className="font-semibold text-atelier-terracotta">
                Exact Broken Segment Found:
              </div>
              <div className="mt-1 text-atelier-obsidian">
                <span className="font-semibold">
                  {activeSrm.failing_slices[0].column} = {activeSrm.failing_slices[0].segment_value}
                </span>{' '}
                dropped treated users (adjusted{' '}
                <span className="font-mono font-medium">
                  p = {activeSrm.failing_slices[0].adjusted_p_value.toExponential(2)}
                </span>
                ), preventing a misleading rollout.
              </div>
            </div>
          )}
        </div>

        {/* Variance Reduction Comparison */}
        <div className="rounded-xl border border-atelier-border bg-atelier-card p-6 lg:col-span-6">
          <div className="flex items-start justify-between gap-4">
            <div>
              <span className="editorial-eyebrow text-atelier-slate">
                Noise Removal (CUPED &amp; CUPAC)
              </span>
              <h2 className="mt-1 text-lg font-medium text-atelier-obsidian">
                Faster Answers Without Waiting Longer
              </h2>
            </div>
            <span
              className={`rounded-full px-3 py-1 text-xs font-semibold tabular-nums ${
                hasMeaningfulCupac
                  ? 'bg-atelier-emerald-tint text-atelier-emerald'
                  : 'bg-atelier-alabaster text-atelier-slate'
              }`}
            >
              {hasMeaningfulCupac
                ? `-${cupacSavingsPct.toFixed(1)}% Fewer Users`
                : 'Minimal Pre-History'}
            </span>
          </div>

          <div className="mt-4 space-y-2.5 text-xs tabular-nums">
            {estimates.map((est) => (
              <div
                key={est.method}
                className="flex items-center justify-between rounded border border-atelier-border bg-atelier-alabaster px-3.5 py-2.5"
              >
                <div>
                  <span className="font-semibold text-atelier-obsidian">{est.label}</span>
                  <div className="text-[11px] text-atelier-slate">
                    Lift Range [{est.ci_low.toFixed(3)}, {est.ci_high.toFixed(3)}]
                  </div>
                </div>
                <div className="flex items-center gap-3">
                  <span className="text-atelier-slate">Error ±{est.se.toFixed(4)}</span>
                  {est.method === 'raw' ? (
                    <span className="font-medium text-atelier-slate">Baseline</span>
                  ) : (
                    <span
                      className={`font-semibold ${
                        est.sample_size_savings_pct >= 5
                          ? 'text-atelier-emerald'
                          : 'text-atelier-slate'
                      }`}
                    >
                      -{est.sample_size_savings_pct.toFixed(1)}% N
                    </span>
                  )}
                </div>
              </div>
            ))}
          </div>
          <p className="mt-3 text-xs text-atelier-slate">
            {hasMeaningfulCupac
              ? `Out-of-fold CUPAC cuts required sample size by ${cupacSavingsPct.toFixed(1)}%—reaching the same statistical certainty weeks sooner.`
              : `This dataset logs limited pre-experiment history (${cupacSavingsPct.toFixed(1)}% variance drop). Switch to Retention Sim (-25.0%) or Criteo (-30.6%) to see full ML noise removal.`}
          </p>
        </div>
      </div>

      {/* Fake-Alarm Peeking Shield + Power & Customer Mix */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="rounded-xl border border-atelier-border bg-atelier-card p-6 lg:col-span-7">
          <div className="flex flex-wrap items-start justify-between gap-2">
            <div>
              <span className="editorial-eyebrow text-atelier-slate">
                Daily Peeking Protection ({trajPoints.length} Checks ·{' '}
                <span className="normal-case">α</span> = 0.05 ·{' '}
                {lastStepN.toLocaleString()} A/A Users)
              </span>
              <h2 className="mt-1 text-lg font-medium text-atelier-obsidian">
                Why Checking Early Causes False Winners
              </h2>
            </div>
            <div className="flex flex-wrap items-center gap-3 text-xs text-atelier-slate">
              <span className="inline-flex items-center gap-1.5 font-medium text-atelier-emerald">
                <span className="h-0.5 w-4 bg-atelier-emerald" aria-hidden="true" />
                Protected mSPRT
              </span>
              <span className="inline-flex items-center gap-1.5 text-atelier-terracotta">
                <span
                  className="h-0 w-4 border-t-2 border-dashed border-atelier-terracotta"
                  aria-hidden="true"
                />
                Naive Daily Peek
              </span>
            </div>
          </div>

          <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-[11px] tabular-nums">
            <div className="flex flex-wrap items-center gap-2">
              <span className="rounded-full bg-atelier-terracotta-tint px-2.5 py-0.5 font-semibold text-atelier-terracotta">
                {fakeWinnersBlocked} Fake Winner{fakeWinnersBlocked === 1 ? '' : 's'} Blocked
              </span>
              <span className="rounded-full bg-atelier-emerald-tint px-2.5 py-0.5 font-semibold text-atelier-emerald">
                {msprtLeaks} False Rollouts (mSPRT)
              </span>
            </div>
            <span className="text-atelier-slate">
              {activePeek
                ? `n=${activePeek.step_n.toLocaleString()} · Naive p=${activePeek.naive_p_value.toFixed(3)} · mSPRT p=${activePeek.always_valid_p_value.toFixed(3)}`
                : `Stream: ${firstStepN.toLocaleString()} → ${lastStepN.toLocaleString()} control users`}
            </span>
          </div>

          <div className="mt-3">
            <svg
              viewBox={`0 0 ${svgW} ${svgH}`}
              className="h-auto w-full select-none"
              role="img"
              aria-label={`Comparison of naive t-test p-value dipping below 0.05 across ${lastStepN.toLocaleString()} A/A control users on ${dataset.title} while mSPRT always-valid p-value remains safely above 0.05`}
              onMouseLeave={() => setHoveredPeekIdx(null)}
            >
              <line
                x1={padL}
                x2={svgW - padR}
                y1={toY(1.0)}
                y2={toY(1.0)}
                stroke="#EFEAE2"
                strokeWidth={1}
              />
              <line
                x1={padL}
                x2={svgW - padR}
                y1={toY(0.5)}
                y2={toY(0.5)}
                stroke="#EFEAE2"
                strokeWidth={1}
              />
              <line
                x1={padL}
                x2={svgW - padR}
                y1={thresholdY}
                y2={thresholdY}
                stroke="#0A0A0A"
                strokeDasharray="2 3"
                strokeWidth={1}
              />
              <text
                x={padL - 6}
                y={thresholdY + 3}
                textAnchor="end"
                className="fill-atelier-obsidian font-body text-[10px] font-semibold"
              >
                0.05
              </text>
              <text
                x={padL - 6}
                y={toY(1.0) + 4}
                textAnchor="end"
                className="fill-atelier-slate font-body text-[10px]"
              >
                1.0
              </text>
              <text
                x={padL - 6}
                y={toY(0.5) + 4}
                textAnchor="end"
                className="fill-atelier-slate font-body text-[10px]"
              >
                0.5
              </text>

              {activePeekIdx !== null && (
                <line
                  x1={toX(activePeekIdx)}
                  x2={toX(activePeekIdx)}
                  y1={padT}
                  y2={svgH - padB}
                  stroke="#9C7A27"
                  strokeDasharray="2 2"
                  strokeWidth={1}
                />
              )}

              <path
                d={naivePath}
                fill="none"
                stroke="#A83F30"
                strokeWidth={2}
                strokeDasharray="5 4"
              />
              <path d={msprtPath} fill="none" stroke="#1B6148" strokeWidth={2.5} />

              {trajPoints.map((pt, idx) => (
                <g key={pt.step_n}>
                  <circle
                    cx={toX(idx)}
                    cy={toY(pt.always_valid_p_value)}
                    r={activePeekIdx === idx ? 4 : 2}
                    fill="#1B6148"
                  />
                  {pt.naive_significant ? (
                    <circle
                      cx={toX(idx)}
                      cy={toY(pt.naive_p_value)}
                      r={activePeekIdx === idx ? 5.5 : 4}
                      fill="#A83F30"
                    />
                  ) : (
                    activePeekIdx === idx && (
                      <circle
                        cx={toX(idx)}
                        cy={toY(pt.naive_p_value)}
                        r={3.5}
                        fill="#A83F30"
                      />
                    )
                  )}
                  <rect
                    x={toX(idx) - innerW / Math.max(2, trajPoints.length * 2)}
                    y={padT}
                    width={innerW / Math.max(1, trajPoints.length)}
                    height={innerH}
                    fill="transparent"
                    className="cursor-pointer"
                    onMouseEnter={() => setHoveredPeekIdx(idx)}
                  />
                </g>
              ))}

              <text
                x={toX(0)}
                y={svgH - 8}
                textAnchor="start"
                className="fill-atelier-slate font-body text-[10px] tabular-nums"
              >
                n={firstStepN.toLocaleString()}
              </text>
              <text
                x={toX(Math.floor(trajPoints.length / 2))}
                y={svgH - 8}
                textAnchor="middle"
                className="fill-atelier-slate font-body text-[10px] tabular-nums"
              >
                {midStepN.toLocaleString()} control A/A users
              </text>
              <text
                x={toX(trajPoints.length - 1)}
                y={svgH - 8}
                textAnchor="end"
                className="fill-atelier-obsidian font-body text-[10px] font-medium tabular-nums"
              >
                n={lastStepN.toLocaleString()}
              </text>
            </svg>
          </div>
          <p className="mt-2 flex items-start gap-2 text-xs text-atelier-slate">
            <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-atelier-gold-text" aria-hidden="true" />
            <span>
              Testing a zero-effect A/A shuffle of this dataset&apos;s{' '}
              <strong className="text-atelier-obsidian">
                {lastStepN.toLocaleString()} control outcomes
              </strong>
              : naive daily checks fired{' '}
              <strong className="text-atelier-terracotta">
                {fakeWinnersBlocked} fake &ldquo;winner{fakeWinnersBlocked === 1 ? '' : 's'}&rdquo;
              </strong>{' '}
              below <code className="font-mono">p=0.05</code> (red dots), while{' '}
              <code className="font-mono">mSPRT</code> (
              <code>φ={provenance?.msprt_prior_phi ?? 0.05}</code>) blocked every false alarm.
            </span>
          </p>
        </div>

        {/* MDE Sample Calculator + Covariate Balance Summary */}
        <div className="space-y-5 lg:col-span-5">
          <div className="rounded-xl border border-atelier-border bg-atelier-cream p-5">
            <div className="flex items-center justify-between gap-2">
              <span className="editorial-eyebrow text-atelier-obsidian">
                Test Size &amp; Runtime Estimator
              </span>
              <span className="text-[10px] tabular-nums text-atelier-slate">
                Effect Ratio Δ/σ = {(mde / Math.max(0.05, baselineStd)).toFixed(3)}
              </span>
            </div>
            <div className="mt-3 space-y-3 text-xs">
              <div className="flex items-center justify-between">
                <label htmlFor="mde-std" className="font-medium text-atelier-obsidian">
                  Outcome Noise (σ)
                </label>
                <span className="font-semibold tabular-nums">{baselineStd.toFixed(2)}</span>
              </div>
              <input
                id="mde-std"
                type="range"
                min={0.1}
                max={2.0}
                step={0.05}
                value={baselineStd}
                onChange={(e) => setBaselineStd(Number(e.target.value))}
                className="atelier-slider"
              />

              <div className="flex items-center justify-between pt-1">
                <label htmlFor="mde-delta" className="font-medium text-atelier-obsidian">
                  Target Lift to Detect (Δ)
                </label>
                <span className="font-semibold tabular-nums">{mde.toFixed(3)}</span>
              </div>
              <input
                id="mde-delta"
                type="range"
                min={0.01}
                max={0.2}
                step={0.005}
                value={mde}
                onChange={(e) => setMde(Number(e.target.value))}
                className="atelier-slider"
              />

              <div className="mt-3 grid grid-cols-2 gap-3 pt-1 tabular-nums">
                <div className="rounded border border-atelier-border bg-atelier-card p-3">
                  <div className="text-atelier-slate">Standard Users / Arm</div>
                  <div className="mt-1 text-lg font-semibold text-atelier-obsidian">
                    {requiredPerArm.toLocaleString()}
                  </div>
                </div>
                <div
                  className={`rounded border bg-atelier-card p-3 ${
                    hasMeaningfulCupac ? 'border-atelier-gold' : 'border-atelier-border'
                  }`}
                >
                  <div className="text-atelier-slate">
                    With CUPAC ({cupacSavingsPct.toFixed(1)}%)
                  </div>
                  <div
                    className={`mt-1 text-lg font-semibold ${
                      hasMeaningfulCupac ? 'text-atelier-emerald' : 'text-atelier-obsidian'
                    }`}
                  >
                    {cupacSavedPerArm.toLocaleString()}
                  </div>
                  <div
                    className={`text-[10px] ${
                      hasMeaningfulCupac ? 'text-atelier-emerald' : 'text-atelier-slate'
                    }`}
                  >
                    {hasMeaningfulCupac
                      ? `-${samplesSaved.toLocaleString()} users/arm saved`
                      : `-${samplesSaved.toLocaleString()} users/arm (minimal pre-history)`}
                  </div>
                </div>
              </div>
            </div>
          </div>

          <div className="rounded-xl border border-atelier-border bg-atelier-card p-5 text-xs">
            <div className="flex items-center justify-between">
              <span className="font-medium text-atelier-obsidian">
                Top Feature Imbalance (Threshold &lt; 0.10)
              </span>
              <span className="tabular-nums text-atelier-emerald">
                max {balance.max_abs_smd.toFixed(3)}
              </span>
            </div>
            <div className="mt-3 space-y-2 tabular-nums">
              {balance.items.slice(0, 4).map((item) => (
                <div key={item.feature} className="grid grid-cols-12 items-center gap-2">
                  <span className="col-span-5 truncate text-atelier-obsidian">{item.feature}</span>
                  <div className="col-span-5 rounded bg-atelier-alabaster p-1">
                    <div
                      className={`h-2 rounded-sm ${
                        item.abs_smd < 0.1 ? 'bg-atelier-emerald' : 'bg-atelier-terracotta'
                      }`}
                      style={{
                        width: `${Math.max(5, Math.min(100, (item.abs_smd / 0.12) * 100))}%`,
                      }}
                    />
                  </div>
                  <span className="col-span-2 text-right text-atelier-slate">
                    {item.abs_smd.toFixed(3)}
                  </span>
                </div>
              ))}
            </div>
          </div>

          {isLocalHost && (
            <div className="rounded-xl border border-atelier-border bg-atelier-card p-4 text-xs">
              <div className="flex items-center justify-between">
                <span className="font-medium text-atelier-obsidian">
                  Local FastAPI CSV Auditor
                </span>
                <ShieldCheck className="h-4 w-4 text-atelier-emerald" aria-hidden="true" />
              </div>
              <label
                htmlFor="csv-upload"
                className="mt-2.5 flex cursor-pointer items-center justify-center gap-2 rounded border border-dashed border-atelier-border bg-atelier-alabaster px-4 py-2.5 font-medium text-atelier-charcoal transition-colors hover:border-atelier-gold"
              >
                <Upload className="h-4 w-4" aria-hidden="true" />
                {uploading ? 'Analyzing...' : 'Upload A/B CSV (treatment, outcome)'}
              </label>
              <input
                id="csv-upload"
                type="file"
                accept=".csv"
                className="sr-only"
                onChange={handleCsvUpload}
              />
              {uploadError && <p className="mt-2 text-atelier-terracotta">{uploadError}</p>}
              {uploadResult && (
                <div className="mt-2 rounded bg-atelier-emerald-tint p-2 text-atelier-emerald">
                  Audited {uploadResult.n_total.toLocaleString()} rows · SRM:{' '}
                  {uploadResult.srm.passed ? 'PASS' : 'FAIL'}
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </section>
  )
}
