<div align="center">

# 🎯 Causal Engine — Uplift & Experiment Lab

**Decision intelligence & trustworthy A/B experimentation engine that targets only *the Persuadables*.**

[![Live Workbench](https://img.shields.io/badge/Live_Workbench-Vercel-000000.svg?logo=vercel)](https://causal-uplift-engine.vercel.app)
[![Python](https://img.shields.io/badge/python-3.12%2B-blue.svg)](pyproject.toml)
[![Next.js](https://img.shields.io/badge/Next.js-16.5.3-111111.svg?logo=nextdotjs)](dashboard/package.json)
[![DuckDB](https://img.shields.io/badge/DuckDB-13.98M_Rows-FFF000.svg?logo=duckdb)](src/causal_uplift_engine/data/loaders.py)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688.svg?logo=fastapi)](src/causal_uplift_engine/api/app.py)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](pyproject.toml)
[![Type Checked: ty](https://img.shields.io/badge/type%20checked-ty-2563EB.svg)](pyproject.toml)
[![Security: Bandit](https://img.shields.io/badge/security-bandit_0_issues-1B6148.svg)](.github/workflows/ci.yml)
[![License: Proprietary](https://img.shields.io/badge/License-Proprietary_(Not_Open_Source)-9C7A27.svg)](#-proprietary-notice--licensing)

*Do not waste budget bribing customers who will buy anyway — or triggering churn among Sleeping Dogs.*

> **Proprietary Notice:** This repository is **not open source**. Source code is published strictly for technical evaluation, architecture review, and interview demonstration (`All Rights Reserved`).

</div>

---

## 🏗️ System Architecture

```text
  ┌───────────────────────────────────────────────────────────────────────────────────┐
  │                       EXPERIMENT & CAMPAIGN DATA TRACKS                           │
  │    Hillstrom RCT (64k)  ·  Retention Stress Sim (12k)  ·  Criteo (13.98M DuckDB)  │
  └─────────────────────────────────────────┬─────────────────────────────────────────┘
                                            │
                       ┌────────────────────┴────────────────────┐
                       ▼                                         ▼
  ┌─────────────────────────────────────────┐  ┌──────────────────────────────────────┐
  │       STAGE 1: DATA TRUST & POWER       │  │    STAGE 2: K-FOLD CAUSAL ENGINE     │
  │  • SRM Chi-Square + Slice Attribution   │  │  • Out-of-Fold Nuisances (mu0,mu1,e) │
  │  • Covariate SMD Balance & Overlap      │  │  • 6 Causal Learners vs. Churn ML     │
  │  • CUPED vs. Cross-Fitted CUPAC         │  │  • Qini (95% Boot CI), AUCC & PEHE   │
  │  • Real-Control mSPRT Peeking Shield    │  │  • ERUPT Policy Value & Knapsack     │
  └────────────────────┬────────────────────┘  └───────────────────┬──────────────────┘
                       │                                           │
                       └────────────────────┬──────────────────────┘
                                            ▼
  ┌───────────────────────────────────────────────────────────────────────────────────┐
  │                   STAGE 3: SAFETY GATES, SQL & ATELIER WORKBENCH                  │
  │   Placebo / Noise / Subset Refuters · Cinelli-Hazlett OVB Sensitivity · ANSI SQL  │
  │         FastAPI (/api/v1) · Next.js 16 Atelier Workbench (Zero Cold Start)        │
  └───────────────────────────────────────────────────────────────────────────────────┘
```

---

## ⚡ The Real-World Business Problem

Standard machine learning answers the wrong question for retention and growth campaigns:

| Paradigm | Question Answered | Fatal Campaign Mistake |
| :--- | :--- | :--- |
| **Standard Predictive ML** | *"Who is most likely to convert or churn ($P(Y=1 \mid X)$)?"* | Over-indexes on loyal **Sure Things** (wasting coupon margin) and provokes **Sleeping Dogs** into unsubscribing. |
| **Naive Fixed-Horizon A/B Test** | *"Did overall treated revenue beat control on average?"* | Suffers silently from **Sample Ratio Mismatch (SRM)** telemetry drops, inflates false wins from **daily peeking**, and drags out weeks without **CUPED/CUPAC**. |
| **Causal Engine (This System)** | *"Who converts **only because** we intervened ($\tau(X) = E[Y(1) - Y(0) \mid X]$), net of offer cost?"* | Isolates **Persuadables**, hard-blocks negative-ROI segments, audits split trustworthiness first, and exports deterministic **5-point ANSI SQL**. |

### The 4 Causal Audience Quadrants

1. **Persuadables** ($\tau(X) > c$): Convert *because* of the offer → **Target first**.
2. **Sure Things** ($\tau(X) \approx 0$, high baseline): Convert anyway → **Skip** to save margin.
3. **Lost Causes** ($\tau(X) \approx 0$, low baseline): Unresponsive → **Skip**.
4. **Sleeping Dogs** ($\tau(X) < 0$): Negatively triggered by outreach → **Hard-block**.

---

## 📊 Cross-Dataset Benchmark Results (Verified End-to-End)

All numbers below are computed deterministically by `causal_uplift_engine.benchmarks.generate_all_snapshots` using strictly out-of-fold cross-fitting (`zero train leakage`) and serialized directly into [`dashboard/src/data/snapshots.json`](dashboard/src/data/snapshots.json).

### Side-by-Side Comparison Across All 3 Tracks

| Metric | 1. E-Commerce Promo Campaign *(Hillstrom Real RCT)* | 2. Retention Stress-Test *(Known-Truth DGP Sim)* | 3. Ad Bidding Scale Trial *(Criteo AI Lab Real RCT)* |
| :--- | :--- | :--- | :--- |
| **Corpus & Sample** | `64,000` shoppers (`11` features; 99.5th-pct winsorized spend) | `12,000` simulated accounts (`4` features + pre-outcome) | `13,979,592` rows in DuckDB (`180,000` uniform reservoir sample, `12` features) |
| **Offer Cost & Unit Value** | `$0.28` / email (`$0.252` Men's / `$0.308` Women's) | `$6.00` / retention incentive | `$0.14` / ad impression (`$12.00` incremental visit value) |
| **SRM Split Check** | `PASS` (`p = 0.8187`, `2:1` split) | `PASS` (`p = 0.2896`, `1:1` split) | `PASS` (`p = 0.3062`, `85:15` split) |
| **Corrupted Bug Attribution** | Pinpoints `channel=Multichannel` (`p = 1.38e-46`) | Pinpoints `platform=ios_safari` (`p = 9.33e-23`) | Pinpoints `traffic_segment=Standard Display` (`p = 1.85e-184`) |
| **Covariate Balance (`<0.10`)** | `PASS` (`max\|SMD\| = 0.0071`, `100%` overlap) | `PASS` (`max\|SMD\| = 0.0419`, `100%` overlap) | `PASS` (`max\|SMD\| = 0.0456`, `100%` overlap) |
| **CUPED vs. CUPAC Savings** | `0.07%` CUPED · `0.04%` CUPAC *(single past-spend log)* | `11.1%` CUPED · **`25.0%` CUPAC** | `1.3%` CUPED · **`30.6%` CUPAC** |
| **mSPRT A/A Peeking Guard** | `21,306` control users · `2` fake winners blocked · `0` leaks | `6,058` control users · `1` fake winner blocked · `0` leaks | `26,845` control users · `2` fake winners blocked · `0` leaks |
| **Winning Causal Learner** | **X-Learner** (`Qini = 0.0364`, `95% CI [0.0137, 0.0560]`) | **Causal Forest** (`Qini = 3.3146`, `95% CI [2.8308, 3.6800]`, `PEHE = 6.674`) | **DR-Learner** (`Qini = 0.0425`, `95% CI [0.0325, 0.0529]`) |
| **Standard Predictive ML** | `Qini = -0.0007` (`ERUPT = -$1,264`) | `Qini = 0.7290` (`ERUPT = +$37,025`) | `Qini = 0.0381` (`ERUPT = +$7,650`, `Cal MAE = 0.4848`) |
| **Optimal Frontier Net Profit** | **`+$3,740`** at `55%` vs. `-$1,372` ML (**`+$5,112` lift**) | **`+$79,883`** at `60%` vs. `+$36,015` ML (**`+$43,868`, `+121.8%`**) | **`+$11,071`** at `15%` vs. `+$9,440` ML (**`+$1,631`, `+17.3%`**) |
| **Refutation & OVB Safety** | `3/3 PASS` · Sensitivity `RV = 2.5%` | `3/3 PASS` · Sensitivity `RV = 11.6%` | `3/3 PASS` · Sensitivity `RV = 1.5%` |

### Key Empirical Insights Across Tracks
1. **Why X-Learner Wins on Hillstrom (`64,000` Real RCT):** With imbalanced `2:1` treatment assignment (`66.7%` emailed, `33.3%` holdout) and weak predictive propensity overlap (`X-Learner` vs. `Predictive ML` Spearman $\rho = 0.165$), imputing counterfactual effects separately in each arm suppresses negative-lift **Sleeping Dogs** (`7,680` users blocked) and turns a `-$1,053` blanket campaign into **`+$2,755`** at `35%` budget (`+$3,740` peak at `55%`). At `35%` (`$6,272` cap), the **Multi-Arm Knapsack** assigns `6,272` Women's emails, `17,223` Men's emails, and `40,505` Holdout skips (`$6,271.97` spent).
2. **Why Causal Forest Excels Under Strong Heterogeneity (`Retention Stress-Test`):** Designed with known ground-truth counterfactuals and `-25%` conversion backlash on long-tenure low-engagement **Sleeping Dogs**, honest sample-split trees reverse-engineer exact segment boundaries (`engagement_score > 0.24 AND history_spend > 76.06 AND recency_days <= 84.56`) and capture **`+$54,882` Net** at `35%` (`+272.8%` vs. Predictive ML).
3. **Why Stopping at 15% Matters on Criteo (`13.98M` Real Ads):** DuckDB summarizes all `13,979,592` impressions out-of-core (`4.70%` visit rate, `+1.03pp` visit ATE) without exhausting RAM. Positive ROI concentrates sharply in the top `15%` (`+$11,071` net profit; `D1` `+$0.62/user`), whereas blindly mailing `100%` destroys **`-$9,206`**, and audited `12`-feature **CUPAC** trims required test size by **`30.6%`**.

---

## 🔍 Feature & Workbench Architecture

### 1. Stage 1: Trustworthy Experimentation (`experiment/`)
- **SRM + Holm-Bonferroni Segment Attribution (`srm.py`):** Chi-square goodness-of-fit test (`α = 0.001`) plus automated per-slice scanning to pinpoint exact telemetry leaks (`Multichannel`, `ios_safari`, `Standard Display`).
- **Covariate Balance & Propensity Overlap (`balance.py`):** Computes standardized mean differences (`|SMD| < 0.10`), common-support retention %, and Kish Effective Sample Size ratio.
- **CUPED & Cross-Fitted CUPAC (`variance_reduction.py`):** Out-of-fold blended LightGBM + Ridge control variate that eliminates target leakage while achieving up to `-30.6%` sample-size reduction.
- **Always-Valid Sequential Testing (`sequential.py`):** Scale-invariant Mixture SPRT (`Johari et al.`) with cumulative max $\Lambda_t$ boundary tested across `16`-checkpoint A/A streams constructed directly from each dataset's real control outcomes.

### 2. Stage 2: Causal Meta-Learners, Policy & Refutation (`uplift/`)
- **Cross-Fitted Nuisances (`cross_fitting.py`):** Leakage-free stratified K-fold estimates $\hat{\mu}_0(X)$, $\hat{\mu}_1(X)$, $\hat{m}(X)$, $\hat{e}(X)$ clipped to $[0.02, 0.98]$, and doubly-robust AIPW pseudo-outcomes.
- **7 Out-of-Fold Benchmarked Estimators (`learners.py`):** `S-Learner`, `T-Learner`, `X-Learner`, `DR-Learner` (regularized Kennedy AIPW), `DML R-Learner` (Nie-Wager orthogonal residuals), `Honest Causal Forest`, and `Standard Predictive ML` negative baseline.
- **Policy Optimization & Audited ANSI SQL (`policy.py`):** `ERUPT` offline policy value, smooth `95%` confidence profit frontier curves, greedy LP-optimal Multi-Choice Knapsack solver, and interval-simplified depth-3 policy trees distilled into **5-point audited ANSI SQL** (`ROW_NUMBER()` grain dedup, `GREATEST`/`LEAST` propensity clamping, pre-rank Sleeping-Dog guard, `NULLIF` safety, deterministic `unit_id` tie-breaking).
- **Refutation & Sensitivity Bounds (`refutation.py`):** Automated *Placebo Permutation*, *Random Common Cause*, *80% Subsample Stability*, and *Cinelli & Hazlett OVB Robustness Value (`RV`)*.

### 3. Atelier Editorial Workbench (`dashboard/`)
1. **Overview:** Interactive **Campaign Budget %** & **Offer Cost** sliders updating the smooth `95% CI` net profit curve, Peak Profit snap button, `$0` breakeven line, CSV/table toggle, 4-quadrant segmentation, and synced Multi-Arm Offer Split.
2. **Data Trust:** 3-gate Fair Split / Balance / Placebo verdict strip, 1-click **"Simulate Tracking Bug"** across all 3 datasets, `CUPED` vs. `CUPAC` speedup breakdown, real-control `mSPRT` A/A peeking guard, dataset-accurate MDE sample calculator, covariate balance bars, and localhost FastAPI CSV auditor.
3. **Model Proof:** 7-model out-of-sample leaderboard, net profit decile breakdown (`D1..D10`), robustness & Spearman rank-agreement matrix, interval-simplified business targeting rules with copyable ANSI SQL, and an interactive **3-Dataset Cross-Track Synthesis** table.

---

## 🛠️ Local Development & Verification

### 1. Python Engine, CLI & FastAPI (`uv` + Python 3.12)

```bash
# Install locked dependencies into .venv
uv sync --locked

# Lint, security scan (Bandit/Ruff S), strict type check & pytest coverage
uv run ruff check src tests
uv run ruff check --select S --ignore S101 src
uv run ty check src
uv run pytest --cov=causal_uplift_engine --cov-report=term-missing --cov-fail-under=80

# Recompute verified JSON snapshots (adds Criteo 13.98M DuckDB summary if cached/downloaded)
uv run causal-engine benchmark -o dashboard/src/data/snapshots.json

# Audit any custom A/B CSV from the command line
uv run causal-engine analyze path/to/ab_test.csv --outcome revenue --pre-outcome pre_spend

# Start local FastAPI server (Swagger UI at http://127.0.0.1:8000/docs)
uv run causal-engine serve
```

### 2. FastAPI Endpoints

| Method & Route | Description |
| :--- | :--- |
| `GET /health` | Service status, DuckDB version, and loaded dataset IDs |
| `GET /api/v1/benchmarks` | Complete multi-dataset verified snapshot corpus |
| `GET /api/v1/benchmarks/{dataset_id}` | Single dataset snapshot (`hillstrom`, `synthetic`, `criteo`) |
| `POST /api/v1/policy/simulate` | Dynamic budget & offer cost simulation with `95% CI` bounds |
| `POST /api/v1/experiment/analyze` | Streaming CSV uploader (25 MB limit, binary arm & schema validation) |

### 3. Atelier Dashboard (`dashboard/`)

```bash
cd dashboard
npm ci
npm run lint
npm run typecheck
npm test
npm run build
npm run dev
```

---

## 🛡️ Security & Dependency Audit Status

Verified locally across both backend and frontend stacks:

- **Static & AST Security (`Bandit` + `Ruff S`):** `0` findings across `2,713` lines of Python (`src/`); HTTPS-validated streaming `httpx` dataset fetching (`_download_dataset_file`), DuckDB Relation API + parameterized queries (`0` SQL string interpolation), sanitized CSV column identifiers, and explicit `RuntimeError` guards.
- **FastAPI Hardening ([`app.py`](src/causal_uplift_engine/api/app.py)):** Chunked `25 MB` upload streaming limit (`HTTP 413`), strict binary treatment arm validation (`{0, 1}`), sanitized parser errors, and origin-restricted CORS (`localhost:3000` / `127.0.0.1:3000`).
- **Frontend Audit (`npm audit`):** Upgraded `next` & `eslint-config-next` to **`16.5.3`** (patched `postcss@8.5.23`), resolving all advisories (`found 0 vulnerabilities`), and configured hardened HTTP response headers in [`next.config.mjs`](dashboard/next.config.mjs) (`X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`, `Permissions-Policy`).
- **Advisory Note (`lightgbm==4.7.0`):** Upstream `pip-audit` flags `CVE-2026-92786` (out-of-bounds write when parsing untrusted external LightGBM text model files / SHAP contrib). This codebase trains fresh models strictly in-memory from numeric arrays and never loads untrusted model files or invokes SHAP contrib paths.

---

## 📁 Project Structure

```text
causal-uplift-engine/
├── .github/workflows/ci.yml          # Ruff, security S-rules, ty, pytest (>=80%), npm audit, build
├── pyproject.toml                    # uv Python 3.12 packaging, Ruff, ty, pytest config
├── README.md
├── src/causal_uplift_engine/
│   ├── cli.py                        # Rich Typer CLI (benchmark, analyze, serve)
│   ├── benchmarks.py                 # End-to-end 3-dataset evaluation & snapshot exporter
│   ├── schemas.py                    # Pydantic v2 contracts across API & snapshots
│   ├── api/                          # FastAPI app & CORS settings
│   ├── data/                         # Hillstrom, synthetic DGP & DuckDB Criteo loaders
│   ├── experiment/                   # SRM + slice attribution, SMD balance, CUPED/CUPAC, mSPRT
│   └── uplift/                       # Cross-fitting, 7 learners, Qini/AUCC/PEHE, ERUPT/SQL, refuters
├── tests/                            # 14 Python unit/integration suites (~87% total coverage)
└── dashboard/
    ├── next.config.mjs               # React strict mode + HTTP security headers
    ├── eslint.config.mjs             # ESLint 9 + Next 16 flat config
    └── src/
        ├── app/                      # Editorial shell & global tokens
        ├── components/               # OverviewStudio, ProfitCurveChart, TrustLabView, BenchmarksView
        ├── data/snapshots.json       # Verified snapshot corpus for zero-cold-start UI
        ├── lib/                      # Currency/delta formatters & Node unit tests
        └── types/snapshots.ts        # Strict TypeScript contracts mirroring schemas.py
```

---

## 🔒 Proprietary Notice & Licensing

**All Rights Reserved — Not Open Source.**

`Causal Engine (causal-uplift-engine)` is a private, proprietary portfolio and technical evaluation system authored by **AAKASH S S**.

- You **may** view the repository contents and live deployment at [causal-uplift-engine.vercel.app](https://causal-uplift-engine.vercel.app) for hiring, technical review, or interview evaluation.
- You **may not** copy, redistribute, sublicense, fork for commercial use, publish derivative packages, or deploy this source code or UI assets in production without explicit written permission from the author.
