# Causal Uplift & A/B Experimentation Engine

> **Live Workbench:** [causal-uplift-engine.vercel.app](https://causal-uplift-engine.vercel.app) *(Zero cold start)*  
> **Target only *the Persuadables*.** An end-to-end **Experimentation & Cost-Aware Causal Decision Engine** combining trustworthy A/B statistics (`SRM` slice root-cause attribution, `SMD` covariate balance, `CUPED`, cross-fitted `CUPAC`, always-valid `mSPRT`) with cross-fitted Causal ML (`S/T/X/DR-Learner`, `DML R-Learner`, honest `Causal Forest`), **Doubly-Robust Policy Evaluation (`ERUPT`)**, **Multi-Arm Knapsack Allocation**, **Causal Refutation & Sensitivity Gates**, FastAPI, and an **Atelier Editorial** Next.js workbench.

---

## Why This Exists (Beyond Churn Prediction & Naive A/B Tests)

Traditional predictive ML answers $P(Y=1 \mid X)$ (*who will convert or churn?*). It wastes campaign spend because outreach affects four distinct causal user groups differently:

1. **Persuadables** ($\tau > 0$): act *because* of the offer → **Target first**.
2. **Sure Things** ($\tau \approx 0$, high baseline): convert anyway → **Skip** to save margin.
3. **Lost Causes** ($\tau \approx 0$, low baseline): unresponsive → **Skip**.
4. **Sleeping Dogs** ($\tau < 0$): negatively triggered by outreach → **Hard block**.

At the same time, standard A/B tests routinely break from undetected **Sample Ratio Mismatch (SRM)** logging drops, false winners triggered by **daily peeking**, and slow convergence without **CUPED/CUPAC**. This repository unifies both stages in one reproducible pipeline.

---

## Verified Benchmark Highlights

Generated reproducibly via `causal_uplift_engine.benchmarks.generate_all_snapshots` across three complementary datasets:

| Track | Corpus Scale | Trust & Power | Top Causal Learner | Policy ROI (vs. Standard Predictive ML) |
| :--- | :--- | :--- | :--- | :--- |
| **E-Commerce Promo Campaign** *(Hillstrom Real RCT, 99.5th-pct Winsorized Spend)* | `64,000` users (`2:1` split) | SRM `PASS` (`p = 0.8187`) · `21,306` A/A stream (`2` fake winners blocked) | **X-Learner** (`Qini = 0.0364`, `ERUPT = +\$3,566`) vs. Churn (`-0.0007`) | **+$2,755 Net** at `35%` cap (`+\$3,229` vs. `-$474` Predictive ML; peak `55%` = `+\$3,740`) |
| **Retention Stress-Test Sim** *(Known-Truth Counterfactual DGP)* | `12,000` users (injected Sleeping Dogs) | SRM `PASS` (`p = 0.2896`) · **CUPAC `-25.0%` N** vs. `-11.1%` CUPED | **Causal Forest** (`Qini = 3.3146`, `ERUPT = +\$76,537`) | **+$54,882 Net** at `35%` cap (`+\$40,160`, `+272.8%` vs. `+\$14,722` Predictive ML) |
| **Ad Bidding Scale Trial** *(Criteo AI Lab Real RCT, DuckDB)* | `13,979,592` rows (`180k` ML sample) | SRM `PASS` (`p = 0.3062`) · **CUPAC `-23.0%` N** vs. `-1.3%` CUPED | **DR-Learner** (`Qini = 0.0425`, `ERUPT = +\$11,383`) | **+$11,071 Net** at `15%` optimal cap (`+\$1,631`, `+17.3%` vs. `+\$9,440` Predictive ML) |

- **Synced Multi-Arm Knapsack (`5%..100%` tiers on Hillstrom):** Assigns exact **Women's E-Mail**, **Men's E-Mail**, or **Skip** allocations at every budget slider tier.
- **Refutation & Sensitivity Safety:** All three datasets pass *Placebo Shuffle*, *Random Noise Injection*, and *80% Subsample Stability* checks (`OVB Sensitivity RV` reported per dataset).

---

## Architecture

```mermaid
flowchart LR
    Data["Data Track: Hillstrom (64k) / Criteo (13.98M via DuckDB) / Synthetic / CSV"] --> Exp["Data Trust: SRM + Segment Scanner, SMD Balance, CUPED/CUPAC, Real-Control mSPRT"]
    Data --> CF["K-Fold Out-of-Fold Cross-Fitting: mu0, mu1, m, e, DR Pseudo-Outcome"]
    CF --> Learners["7 Estimators: Predictive Baseline, S, T, X, DR-Learner, DML (R-Learner), Causal Forest"]
    Learners --> Eval["Model Proof: Qini + 95% CI, AUCC, ERUPT, Net Profit Deciles, Multi-Arm Knapsack, ANSI SQL"]
    Eval --> Ref["Causal Safety: Placebo, Random Cause, Subset Refuters & OVB Sensitivity RV"]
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

# Recompute snapshot JSON (downloads Hillstrom 64k; add --download-criteo for 13.98M DuckDB track)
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
npm run typecheck
npm test
npm run lint -- --max-warnings=0
npm run dev
```

Open `http://localhost:3000` to explore:
1. **Overview:** Interactive **Campaign Budget %** and **Offer Cost** sliders updating the smooth 95% CI net profit curve (`Causal` vs. `Churn ML` vs. `$0` breakeven), 4-quadrant audience breakdown, and 1:1 synced `Audience Offer Split`.
2. **Data Trust:** Split Integrity gate (`SRM`), 1-click **"Simulate Tracking Bug"** across all 3 datasets (injecting a silent 30% treated-event logging drop into one segment to verify Holm-Bonferroni root-cause attribution), `CUPED` vs. `CUPAC` speedup, dataset-grounded `mSPRT` A/A peeking guard, runtime calculator, and localhost CSV uploader (`127.0.0.1:8000`).
3. **Model Proof:** Full 7-model out-of-sample leaderboard with 95% bootstrap CIs, Net Profit per User by Decile (`D1..D10`), robustness safety gates, expandable Spearman rank-agreement matrix, plain-English targeting rules, and audited 5-point ANSI SQL.
