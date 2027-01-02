"""Production FastAPI backend for Causal Uplift & A/B Experimentation Engine."""

from __future__ import annotations

import io
import json
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

import duckdb
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from causal_uplift_engine.api.config import settings
from causal_uplift_engine.benchmarks import generate_all_snapshots
from causal_uplift_engine.experiment.analyzer import analyze_experiment
from causal_uplift_engine.schemas import ExperimentReport


class PolicySimulationRequest(BaseModel):
    dataset_id: str = "hillstrom"
    budget_pct: int = Field(default=35, ge=5, le=100)
    offer_cost: float = Field(default=0.50, ge=0.0, le=500.0)


def _snapshot_path() -> Path:
    root = Path(__file__).resolve().parents[3]
    dash_path = root / "dashboard" / "src" / "data" / "snapshots.json"
    if dash_path.exists():
        return dash_path
    return root / "data" / "snapshots.json"


def _load_or_build_snapshots() -> dict[str, Any]:
    snap = _snapshot_path()
    if snap.exists():
        return json.loads(snap.read_text(encoding="utf-8"))
    return generate_all_snapshots(output_path=snap, include_criteo=False, download_criteo=False)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    if not getattr(app.state, "snapshots", None):
        app.state.snapshots = _load_or_build_snapshots()
    yield
    app.state.snapshots = {}


def create_app(*, preload_snapshots: dict[str, Any] | None = None) -> FastAPI:
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type"],
    )
    if preload_snapshots is not None:
        app.state.snapshots = preload_snapshots

    @app.get("/health")
    def health() -> dict[str, Any]:
        datasets = getattr(app.state, "snapshots", {}).get("datasets", {})
        return {
            "status": "ok",
            "version": settings.app_version,
            "duckdb_version": duckdb.__version__,
            "datasets": list(datasets.keys()),
        }

    @app.get("/api/v1/benchmarks")
    def get_all_benchmarks() -> dict[str, Any]:
        return getattr(app.state, "snapshots", {})

    @app.get("/api/v1/benchmarks/{dataset_id}")
    def get_benchmark(dataset_id: str) -> dict[str, Any]:
        ds = getattr(app.state, "snapshots", {}).get("datasets", {}).get(dataset_id)
        if ds is None:
            raise HTTPException(status_code=404, detail=f"Unknown dataset_id: {dataset_id}")
        return ds

    @app.post("/api/v1/policy/simulate")
    def simulate_policy(req: PolicySimulationRequest) -> dict[str, Any]:
        ds = getattr(app.state, "snapshots", {}).get("datasets", {}).get(req.dataset_id)
        if ds is None:
            raise HTTPException(status_code=404, detail=f"Unknown dataset_id: {req.dataset_id}")
        grid = ds["budget_grid"]
        point = min(grid, key=lambda pt: abs(pt["budget_pct"] - req.budget_pct))
        k = point["targeted_count"]
        n_rows = ds["n_rows"]
        causal_net = point["causal_gross_uplift"] - req.offer_cost * k
        causal_margin = 1.96 * float(point.get("causal_se", 0.0))
        churn_net = point["churn_gross_uplift"] - req.offer_cost * k
        treat_all_gross = grid[-1]["causal_gross_uplift"]
        treat_all_net = treat_all_gross - req.offer_cost * n_rows
        return {
            "dataset_id": req.dataset_id,
            "budget_pct": point["budget_pct"],
            "targeted_count": k,
            "offer_cost": req.offer_cost,
            "causal_net_profit": round(causal_net, 2),
            "causal_ci_low": round(causal_net - causal_margin, 2),
            "causal_ci_high": round(causal_net + causal_margin, 2),
            "churn_ml_net_profit": round(churn_net, 2),
            "treat_all_net_profit": round(treat_all_net, 2),
            "profit_lift_over_churn": round(causal_net - churn_net, 2),
        }

    @app.post("/api/v1/experiment/analyze", response_model=ExperimentReport)
    async def analyze_uploaded_experiment(
        file: Annotated[UploadFile, File(...)],
        outcome_col: Annotated[str, Form()] = "outcome",
        treatment_col: Annotated[str, Form()] = "treatment",
        pre_outcome_col: Annotated[str | None, Form()] = None,
    ) -> ExperimentReport:
        max_bytes = 25 * 1024 * 1024
        chunks: list[bytes] = []
        total_read = 0
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            total_read += len(chunk)
            if total_read > max_bytes:
                raise HTTPException(status_code=413, detail="CSV file exceeds 25MB upload limit.")
            chunks.append(chunk)
        content = b"".join(chunks)
        try:
            df = pd.read_csv(io.BytesIO(content))
        except Exception as exc:
            raise HTTPException(
                status_code=400, detail="Invalid or malformed CSV payload."
            ) from exc

        if df.empty or outcome_col not in df.columns or treatment_col not in df.columns:
            raise HTTPException(
                status_code=400,
                detail=f"CSV must contain non-empty '{treatment_col}' and '{outcome_col}' columns.",
            )
        treatment_vals = set(pd.to_numeric(df[treatment_col], errors="coerce").dropna().unique())
        if not treatment_vals or not treatment_vals.issubset({0, 1}) or len(treatment_vals) < 2:
            raise HTTPException(
                status_code=400,
                detail=f"Column '{treatment_col}' must contain both binary arms (0 and 1).",
            )
        numeric_features = [
            col
            for col in df.select_dtypes(include=["number"]).columns
            if col not in {outcome_col, treatment_col, pre_outcome_col}
        ][:8]
        slice_cols = [
            col for col in df.select_dtypes(exclude=["number", "bool", "datetime"]).columns
        ][:2]
        return analyze_experiment(
            df,
            outcome_col=outcome_col,
            treatment_col=treatment_col,
            pre_outcome_col=pre_outcome_col if pre_outcome_col in df.columns else None,
            feature_cols=numeric_features,
            slice_cols=slice_cols,
        )

    return app


app = create_app()
