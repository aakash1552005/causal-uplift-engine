'use client'

import React, { useMemo, useState } from 'react'
import { AlertTriangle, CheckCircle2, ShieldCheck, Upload } from 'lucide-react'
import type { DatasetSnapshot, ExperimentReport } from '@/types/snapshots'

interface TrustLabViewProps {
  dataset: DatasetSnapshot
}

export function TrustLabView({ dataset }: TrustLabViewProps) {
  const [simulateBug, setSimulateBug] = useState(false)
  const [baselineStd, setBaselineStd] = useState(0.5)
  const [mde, setMde] = useState(0.03)

  // Optional custom CSV upload state (connects cleanly to local FastAPI when running)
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
    return Math.ceil((2 * (zAlpha + zBeta) ** 2 * baselineStd ** 2) / Math.max(1e-6, mde ** 2))
  }, [baselineStd, mde])

  const cupacSavedPerArm = Math.round(
    requiredPerArm * (1 - dataset.experiment.cupac.sample_size_savings_pct / 100)
  )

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
          ? `FastAPI backend unavailable (${err.message}). Start locally via "causal-engine serve" to run custom CSV audits.`
          : 'Failed to analyze CSV.'
      )
    } finally {
      setUploading(false)
    }
  }

  const trajPoints = dataset.aa_peeking_trajectory.points
  const maxP = 1.0
  const svgW = 560
  const svgH = 210
  const padL = 46
  const padR = 16
  const padT = 16
  const padB = 28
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
    dataset.experiment.raw_estimate,
    dataset.experiment.cuped,
    dataset.experiment.cupac,
  ]

  return (
    <section aria-label="Experiment Trust and Speedup Lab" className="space-y-8">
      <div className="flex flex-col justify-between gap-4 border-b border-atelier-border pb-6 md:flex-row md:items-end">
        <div>
          <p className="editorial-eyebrow">Experiment Hygiene · {dataset.title}</p>
          <h1 className="mt-1 font-display text-4xl font-normal text-atelier-obsidian">
            Trustworthy A/B Tests,{' '}
            <span className="italic text-atelier-gold-text">Twice as Fast</span>
          </h1>
          <p className="mt-1 text-sm text-atelier-slate">
            Catch telemetry skew (SRM), accelerate power with CUPAC, and eliminate daily peeking
            false positives via mSPRT.
          </p>
        </div>

        {dataset.corrupted_srm_demo && (
          <button
            type="button"
            onClick={() => setSimulateBug((v) => !v)}
            className={`cursor-pointer rounded border px-4 py-2 text-xs font-medium uppercase tracking-[0.14em] transition-colors ${
              simulateBug
                ? 'border-atelier-terracotta bg-atelier-terracotta text-atelier-alabaster'
                : 'border-atelier-obsidian bg-atelier-card text-atelier-obsidian hover:bg-atelier-cream'
            }`}
          >
            {simulateBug ? 'Restore Clean Telemetry' : 'Simulate Logging Bug (SRM)'}
          </button>
        )}
      </div>

      {/* SRM + Balance Row */}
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
                Split Integrity (SRM Chi-Square)
              </span>
              <h2 className="mt-1 text-lg font-medium text-atelier-obsidian">
                {activeSrm.passed
                  ? 'Randomization Split Healthy'
                  : 'Sample Ratio Mismatch Detected'}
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
              {activeSrm.passed ? 'PASS' : 'HALT LAUNCH'}
            </span>
          </div>

          <div className="mt-4 grid grid-cols-3 gap-3 text-xs tabular-nums">
            <div className="rounded border border-atelier-border bg-atelier-alabaster p-3">
              <div className="text-atelier-slate">Control Ratio</div>
              <div className="mt-0.5 text-base font-semibold text-atelier-obsidian">
                {((activeSrm.observed_ratios['0'] ?? 0) * 100).toFixed(2)}%
              </div>
            </div>
            <div className="rounded border border-atelier-border bg-atelier-alabaster p-3">
              <div className="text-atelier-slate">Treated Ratio</div>
              <div className="mt-0.5 text-base font-semibold text-atelier-obsidian">
                {((activeSrm.observed_ratios['1'] ?? 0) * 100).toFixed(2)}%
              </div>
            </div>
            <div className="rounded border border-atelier-border bg-atelier-alabaster p-3">
              <div className="text-atelier-slate">SRM p-value</div>
              <div className="mt-0.5 text-base font-semibold text-atelier-obsidian">
                {activeSrm.p_value.toExponential(2)}
              </div>
            </div>
          </div>

          {activeSrm.failing_slices.length > 0 && (
            <div className="mt-4 rounded-lg border border-atelier-terracotta/40 bg-atelier-card p-3 text-xs">
              <div className="font-semibold text-atelier-terracotta">
                Root-Cause Segment Pinpointed:
              </div>
              <div className="mt-1 text-atelier-obsidian">
                Slice{' '}
                <span className="font-semibold">
                  {activeSrm.failing_slices[0].column} = {activeSrm.failing_slices[0].segment_value}
                </span>{' '}
                failed SRM with adjusted{' '}
                <span className="font-mono font-medium">
                  p = {activeSrm.failing_slices[0].adjusted_p_value.toExponential(2)}
                </span>{' '}
                even though overall traffic diluted the skew.
              </div>
            </div>
          )}
        </div>

        {/* Variance Reduction Comparison */}
        <div className="rounded-xl border border-atelier-border bg-atelier-card p-6 lg:col-span-6">
          <div className="flex items-start justify-between gap-4">
            <div>
              <span className="editorial-eyebrow text-atelier-slate">
                CUPED &amp; Cross-Fitted CUPAC
              </span>
              <h2 className="mt-1 text-lg font-medium text-atelier-obsidian">
                Variance Reduction &amp; Confidence Tightening
              </h2>
            </div>
            <span className="rounded-full bg-atelier-emerald-tint px-3 py-1 text-xs font-semibold tabular-nums text-atelier-emerald">
              -{dataset.experiment.cupac.variance_reduction_pct.toFixed(1)}% Variance
            </span>
          </div>

          <div className="mt-4 space-y-3 text-xs tabular-nums">
            {estimates.map((est) => (
              <div
                key={est.method}
                className="flex items-center justify-between rounded border border-atelier-border bg-atelier-alabaster px-3.5 py-2.5"
              >
                <div>
                  <span className="font-semibold uppercase tracking-wider text-atelier-obsidian">
                    {est.method}
                  </span>
                  <span className="ml-2 text-atelier-slate">
                    CI [{est.ci_low.toFixed(3)}, {est.ci_high.toFixed(3)}]
                  </span>
                </div>
                <div className="flex items-center gap-4">
                  <span className="text-atelier-slate">SE = {est.se.toFixed(4)}</span>
                  {est.method === 'raw' ? (
                    <span className="font-medium text-atelier-slate">Baseline</span>
                  ) : (
                    <span className="font-semibold text-atelier-emerald">
                      -{est.sample_size_savings_pct.toFixed(1)}% N
                    </span>
                  )}
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Sequential mSPRT Chart + MDE Power & Custom Upload */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="rounded-xl border border-atelier-border bg-atelier-card p-6 lg:col-span-7">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <span className="editorial-eyebrow text-atelier-slate">
                A/A Continuous Peeking Simulation
              </span>
              <h2 className="mt-1 text-lg font-medium text-atelier-obsidian">
                Why Daily Peeking Lies (and mSPRT Stops False Alarms)
              </h2>
            </div>
            <div className="flex items-center gap-4 text-xs text-atelier-slate">
              <span className="inline-flex items-center gap-1.5 font-medium text-atelier-emerald">
                <span className="h-0.5 w-4 bg-atelier-emerald" aria-hidden="true" />
                mSPRT p-value
              </span>
              <span className="inline-flex items-center gap-1.5 text-atelier-terracotta">
                <span
                  className="h-0 w-4 border-t-2 border-dashed border-atelier-terracotta"
                  aria-hidden="true"
                />
                Naive t-test p-value
              </span>
            </div>
          </div>

          <div className="mt-4">
            <svg
              viewBox={`0 0 ${svgW} ${svgH}`}
              className="h-auto w-full"
              role="img"
              aria-label="Comparison of naive t-test p-value dipping below 0.05 false alarm line on A/A test while mSPRT always-valid p-value remains safely above 0.05"
            >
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

              <path
                d={naivePath}
                fill="none"
                stroke="#A83F30"
                strokeWidth={2}
                strokeDasharray="5 4"
              />
              <path d={msprtPath} fill="none" stroke="#1B6148" strokeWidth={2.5} />

              {trajPoints.map(
                (pt, idx) =>
                  pt.naive_significant && (
                    <circle
                      key={idx}
                      cx={toX(idx)}
                      cy={toY(pt.naive_p_value)}
                      r={4}
                      fill="#A83F30"
                    />
                  )
              )}
            </svg>
          </div>
          <p className="mt-2 text-xs text-atelier-slate">
            Red markers highlight false &ldquo;statistical significance&rdquo; on a pure null A/A
            stream. The solid green{' '}
            <strong className="text-atelier-obsidian">mSPRT Always-Valid</strong> curve blocks
            premature launches across every peek.
          </p>
        </div>

        {/* MDE Sample Calculator + Custom CSV Upload */}
        <div className="space-y-6 lg:col-span-5">
          <div className="rounded-xl border border-atelier-border bg-atelier-cream p-6">
            <span className="editorial-eyebrow text-atelier-obsidian">
              Power &amp; CUPAC Speedup Calculator
            </span>
            <div className="mt-4 space-y-3 text-xs">
              <div className="flex items-center justify-between">
                <label htmlFor="mde-std" className="font-medium text-atelier-obsidian">
                  Outcome Std Dev (σ)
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
                  Minimum Detectable Lift (Δ)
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

              <div className="mt-4 grid grid-cols-2 gap-3 pt-2 tabular-nums">
                <div className="rounded border border-atelier-border bg-atelier-card p-3">
                  <div className="text-atelier-slate">Standard N / Arm</div>
                  <div className="mt-1 text-lg font-semibold text-atelier-obsidian">
                    {requiredPerArm.toLocaleString()}
                  </div>
                </div>
                <div className="rounded border border-atelier-gold bg-atelier-card p-3">
                  <div className="text-atelier-slate">With CUPAC / Arm</div>
                  <div className="mt-1 text-lg font-semibold text-atelier-emerald">
                    {cupacSavedPerArm.toLocaleString()}
                  </div>
                </div>
              </div>
            </div>
          </div>

          {/* Optional Live FastAPI CSV Auditor */}
          <div className="rounded-xl border border-atelier-border bg-atelier-card p-5 text-xs">
            <div className="flex items-center justify-between">
              <span className="font-medium text-atelier-obsidian">
                Audit Custom CSV via Local FastAPI
              </span>
              <ShieldCheck className="h-4 w-4 text-atelier-emerald" aria-hidden="true" />
            </div>
            <label
              htmlFor="csv-upload"
              className="mt-3 flex cursor-pointer items-center justify-center gap-2 rounded border border-dashed border-atelier-border bg-atelier-alabaster px-4 py-3 font-medium text-atelier-charcoal transition-colors hover:border-atelier-gold"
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
              <div className="mt-2 rounded bg-atelier-emerald-tint p-2.5 text-atelier-emerald">
                Audited {uploadResult.n_total.toLocaleString()} rows · SRM:{' '}
                {uploadResult.srm.passed ? 'PASS' : 'FAIL'} · Raw ATE{' '}
                {uploadResult.raw_estimate.ate.toFixed(4)}
              </div>
            )}
          </div>
        </div>
      </div>
    </section>
  )
}
