'use client'

import React, { useMemo, useState } from 'react'
import rawSnapshots from '@/data/snapshots.json'
import type { SnapshotsPayload } from '@/types/snapshots'
import { OverviewStudio } from '@/components/OverviewStudio'
import { TrustLabView } from '@/components/TrustLabView'
import { BenchmarksView } from '@/components/BenchmarksView'

type TabId = 'overview' | 'trust' | 'benchmarks'

const TABS: Array<{ id: TabId; label: string }> = [
  { id: 'overview', label: 'Overview' },
  { id: 'trust', label: 'Data Trust' },
  { id: 'benchmarks', label: 'Model Proof' },
]

export default function CausalWorkbenchPage() {
  const payload = rawSnapshots as SnapshotsPayload
  const datasetList = useMemo(() => Object.values(payload.datasets), [payload])

  const defaultId = payload.datasets.hillstrom
    ? 'hillstrom'
    : (datasetList[0]?.dataset_id ?? 'synthetic')

  const [datasetId, setDatasetId] = useState<string>(defaultId)
  const [activeTab, setActiveTab] = useState<TabId>('overview')

  const activeDataset = payload.datasets[datasetId] ?? datasetList[0]

  const handleTabKeyDown = (e: React.KeyboardEvent<HTMLButtonElement>, idx: number) => {
    if (e.key === 'ArrowRight') {
      setActiveTab(TABS[(idx + 1) % TABS.length].id)
    } else if (e.key === 'ArrowLeft') {
      setActiveTab(TABS[(idx - 1 + TABS.length) % TABS.length].id)
    }
  }

  return (
    <div className="flex min-h-screen flex-col bg-atelier-alabaster text-atelier-obsidian">
      {/* Top Editorial Announcement Strip */}
      <div className="bg-atelier-obsidian px-4 py-2 text-center font-body text-[11px] font-medium uppercase tracking-[0.2em] text-atelier-alabaster">
        Hillstrom 64k · Retention Sim 12k · Criteo 13.98M Trials · Zero Cold Start
      </div>

      {/* Single Clean Responsive Sticky Header */}
      <header className="sticky top-0 z-30 border-b border-atelier-border bg-atelier-card/95 backdrop-blur-sm">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-x-4 gap-y-2.5 px-4 py-3 sm:px-6 lg:px-8">
          <div className="flex shrink-0 flex-col">
            <span className="font-display text-lg font-semibold tracking-[0.12em] text-atelier-obsidian sm:text-xl sm:tracking-[0.14em]">
              CAUSAL ENGINE
            </span>
            <span className="font-body text-[9px] font-medium uppercase tracking-[0.2em] text-atelier-gold-text sm:tracking-[0.28em]">
              Uplift &amp; Experiment Lab
            </span>
          </div>

          <nav
            aria-label="Primary Views"
            role="tablist"
            className="order-3 flex w-full items-center justify-between border-t border-atelier-border/70 pt-2 md:order-2 md:w-auto md:justify-center md:gap-8 md:border-t-0 md:pt-0"
          >
            {TABS.map((tab, idx) => {
              const selected = activeTab === tab.id
              return (
                <button
                  key={tab.id}
                  id={`tab-${tab.id}`}
                  role="tab"
                  type="button"
                  aria-selected={selected}
                  aria-controls={`panel-${tab.id}`}
                  tabIndex={selected ? 0 : -1}
                  onClick={() => setActiveTab(tab.id)}
                  onKeyDown={(e) => handleTabKeyDown(e, idx)}
                  className={`editorial-nav-link whitespace-nowrap py-1.5 ${
                    selected ? 'text-atelier-obsidian' : 'text-atelier-slate'
                  }`}
                >
                  {tab.label}
                  {selected && (
                    <span
                      className="absolute inset-x-0 -bottom-px h-0.5 bg-atelier-gold"
                      aria-hidden="true"
                    />
                  )}
                </button>
              )
            })}
          </nav>

          <div className="order-2 flex min-w-0 items-center md:order-3">
            <label htmlFor="dataset-select" className="sr-only">
              Select Experiment Dataset
            </label>
            <select
              id="dataset-select"
              value={activeDataset.dataset_id}
              onChange={(e) => setDatasetId(e.target.value)}
              className="max-w-[175px] cursor-pointer truncate rounded-full border border-atelier-border bg-atelier-alabaster px-3 py-1.5 font-body text-xs font-medium text-atelier-obsidian transition-colors hover:border-atelier-gold sm:max-w-xs sm:px-3.5"
            >
              {datasetList.map((ds) => (
                <option key={ds.dataset_id} value={ds.dataset_id}>
                  {ds.title}
                </option>
              ))}
            </select>
          </div>
        </div>
      </header>

      {/* Main Content Container */}
      <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-8 sm:px-6 lg:px-8">
        <div
          id={`panel-${activeTab}`}
          role="tabpanel"
          aria-labelledby={`tab-${activeTab}`}
        >
          {activeTab === 'overview' && (
            <OverviewStudio
              dataset={activeDataset}
              onJumpToBenchmarks={() => setActiveTab('benchmarks')}
            />
          )}
          {activeTab === 'trust' && <TrustLabView dataset={activeDataset} />}
          {activeTab === 'benchmarks' && (
            <BenchmarksView
              dataset={activeDataset}
              allDatasets={datasetList}
              onSelectDataset={setDatasetId}
            />
          )}
        </div>
      </main>

      {/* Subtle Editorial Footer */}
      <footer className="border-t border-atelier-border bg-atelier-card px-4 py-5">
        <div className="mx-auto flex max-w-7xl flex-col items-center justify-between gap-2 text-xs text-atelier-slate sm:flex-row sm:px-6 lg:px-8">
          <span>
            Causal Decision Engine · Uplift Targeting, Fair-Split Integrity &amp; ROI Optimization
          </span>
          <span className="tabular-nums">
            Corpus: {activeDataset.total_corpus_rows.toLocaleString()} total trials audited
          </span>
        </div>
      </footer>
    </div>
  )
}
