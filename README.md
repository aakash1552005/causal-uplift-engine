# Causal Uplift & A/B Experimentation Engine

> **Live Workbench:** [causal-uplift-engine.vercel.app](https://causal-uplift-engine.vercel.app) *(Zero cold start)*  
> **Target only *the Persuadables*.** An end-to-end **Experimentation & Cost-Aware Causal Decision Engine** pairing trustworthy A/B statistics (`SRM`, `SMD Balance`, `CUPED`, cross-fitted `CUPAC`, always-valid `mSPRT`) with cross-fitted Causal ML (`S/T/X/DR-Learner`, `DML R-Learner`, honest `Causal Forest`), **Doubly-Robust Policy Evaluation (`ERUPT`)**, **Multi-Arm Knapsack Allocation**, **Refutation/Sensitivity Gates**, FastAPI, and an **Atelier Editorial** interactive Next.js workbench.

---

## Why This Exists (Beyond Churn Prediction & Naive A/B Tests)

Traditional predictive ML answers $P(Y=1 \mid X)$ (*who will churn or convert?*). It fails because promotions, retention discounts, and interventions act differently across four causal user segments:

1. **Persuadables** ($\tau > 0$): convert/stay *because* of the offer → **Target first**.
2. **Sure Things** ($\tau \approx 0$, high baseline): convert anyway → **Skip** to save margin.
3. **Lost Causes** ($\tau \approx 0$, low baseline): won't respond → **Skip**.
4. **Sleeping Dogs** ($\tau < 0$): negatively triggered by outreach (churn/unsubscribe) → **Hard block**.

At the same time, raw A/B tests suffer from undetected **Sample Ratio Mismatch (SRM)**, premature false alarms from **daily peeking**, and slow sample sizes without **CUPED/CUPAC**. This engine unifies both stages into a single auditable pipeline.

---

## Verified Benchmark Highlights

All metrics below were produced reproducibly by `causal_uplift_engine.benchmarks.generate_all_snapshots` across three complementary tracks:

| Track | Corpus Scale | Trust & Power | Top Causal Learner | Policy ROI (35% Budget) vs. Treat All / Churn ML |
| :--- | :--- | :--- | :--- | :--- |
| **E-Commerce Promo Campaign** *(Hillstrom Real RCT, 99.5% Winsorized Spend)* | `64,000` users (`2:1` split) | SRM `PASS` (`p = 0.8187`) | **X-Learner** (`Qini = 0.0364`), **Causal Forest** (`ERUPT = +\$490`) vs. Churn (`-0.0007`) | **+\$2,755 Net** vs. `-\$474` Churn ML & `-\$1,053` Treat All |
| **Ad Bidding Scale Trial** *(Criteo AI Lab Real RCT, DuckDB)* | `13,979,592` rows total (`180k` ML sample) | SRM `PASS` (`p = 0.3062`), **CUPAC `-23.0%` var** vs. `-1.3%` CUPED | **DR-Learner** (`Qini = 0.0425`, `ERUPT = +\$11,501`) | **+\$5,959 Net** vs. `-\$9,206` Treat All |
| **Retention Stress-Test Sim** *(Known-Truth DGP)* | `12,000` users (injected Sleeping Dogs) | SRM `PASS` (`p = 0.2896`), **CUPAC `-25.0%` var** vs. `-11.1%` CUPED | **Causal Forest** (`Qini = 3.3146`, `ERUPT = +\$76,537`) | **+\$54,882 Net** vs. `+\$14,722` Churn ML & `+\$27,433` Treat All |

- **Hillstrom Multi-Arm Knapsack Allocation** (`$16,000` cap across `No E-Mail`, `Mens`, `Womens`): allocates `24,531` Mens + `9,020` Womens + `30,449` Holdout (`\$15,999.95` spent).
- **Sensitivity & Refutation Gates:** All tracks pass *Placebo Treatment Permutation*, *Random Common Cause Injection*, and *80% Data Subset Stability*.

---

## Architecture

```mermaid
flowchart LR
    Data["Data Track: Hillstrom (64k) / Criteo (13.98M via DuckDB) / Synthetic / CSV"] --> Exp["Experiment Hygiene: SRM + Slice Locator, SMD Balance, CUPED/CUPAC, mSPRT"]
    Data --> CF["K-Fold Out-of-Fold Cross-Fitting: mu0, mu1, m, e, DR Pseudo-Outcome"]
    CF --> Learners["7 Estimators: Churn ML, S, T, X, DR-Learner, DML (R-Learner), Honest Causal Forest"]
    Learners --> Eval["Metrics & Policy: Qini + 95% CI, AUUC, AUCC, Decile Cal, ERUPT, MCKP Knapsack, SQL Tree"]
    Eval --> Ref["Causal Safety: Placebo, Random Common Cause, Subset Refuters & OVB Sensitivity RV"]
    Ref --> UI["FastAPI (/api/v1) + Atelier Editorial Next.js Workbench (Zero Cold Start)"]
```

---

## Quickstart

### 1. Python Engine, Benchmarks & FastAPI

```bash
uv sync
uv run pytest --cov=causal_uplift_engine --cov-fail-under=80
uv run ruff check src tests
uv run ty check src

# Recompute benchmark JSON (downloads Hillstrom 64k; add --download-criteo for 13.98M DuckDB track)
uv run causal-engine benchmark

# Audit any custom experiment CSV from the terminal
uv run causal-engine analyze path/to/ab_test.csv --outcome revenue --pre-outcome pre_spend

# Start FastAPI server (http://127.0.0.1:8000/docs)
uv run causal-engine serve
```

### 2. Atelier Editorial Dashboard (`dashboard/`)

```bash
cd dashboard
npm install
npm run dev
```

Open `http://localhost:3000` to explore:
1. **Overview:** Interactive **Campaign Budget %** and **Offer Cost** sliders updating the net profit curve (`Causal Uplift` vs. `Churn Baseline`), 4-quadrant user split, and multi-arm allocation in real time.
2. **Trust Lab:** SRM health + 1-click **"Simulate Logging Bug"** slice detector, `CUPED` vs. `CUPAC` confidence tightening, A/A `mSPRT` vs. naive peeking trajectory, Power calculator, and optional custom CSV upload via FastAPI.
3. **Benchmarks & SQL:** Full 7-model leaderboard with 95% bootstrap CIs, diverging `D1..D10` uplift calibration chart, refutation & sensitivity summary, and copy-ready SQL targeting rules.
