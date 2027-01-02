"""FastAPI & CLI verification tests."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from typer.testing import CliRunner

from causal_uplift_engine.api.app import create_app
from causal_uplift_engine.benchmarks import evaluate_dataset_snapshot
from causal_uplift_engine.cli import app as cli_app
from causal_uplift_engine.data.synthetic import generate_causal_dataset


def test_fastapi_endpoints_and_csv_upload() -> None:
    df = generate_causal_dataset(n=1500, seed=12)
    snap = evaluate_dataset_snapshot(
        dataset_id="synthetic",
        title="Test",
        subtitle="Test sub",
        df=df,
        feature_cols=["recency_days", "history_spend", "engagement_score", "tenure_months"],
        outcome_col="revenue",
        pre_outcome_col="pre_outcome",
        slice_col="platform",
        default_offer_cost=4.0,
        n_splits=3,
        n_bootstrap=15,
        seed=12,
    )
    app = create_app(preload_snapshots={"schema_version": "1.0.0", "datasets": {"synthetic": snap}})
    client = TestClient(app)

    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["datasets"] == ["synthetic"]

    b = client.get("/api/v1/benchmarks/synthetic")
    assert b.status_code == 200
    assert len(b.json()["models"]) >= 6

    sim = client.post(
        "/api/v1/policy/simulate",
        json={"dataset_id": "synthetic", "budget_pct": 35, "offer_cost": 5.0},
    )
    assert sim.status_code == 200
    sim_body = sim.json()
    assert "causal_net_profit" in sim_body
    assert sim_body["causal_ci_low"] <= sim_body["causal_net_profit"] <= sim_body["causal_ci_high"]
    assert snap["corrupted_srm_demo"] is not None
    assert snap["corrupted_srm_demo"]["report"]["passed"] is False
    assert len(snap["corrupted_srm_demo"]["report"]["failing_slices"]) >= 1

    csv_bytes = df.to_csv(index=False).encode("utf-8")
    up = client.post(
        "/api/v1/experiment/analyze",
        files={"file": ("exp.csv", csv_bytes, "text/csv")},
        data={
            "outcome_col": "revenue",
            "treatment_col": "treatment",
            "pre_outcome_col": "pre_outcome",
        },
    )
    assert up.status_code == 200
    assert up.json()["srm"]["passed"] is True

    # Security / validation boundary checks on CSV upload
    bad_arm = df.assign(treatment=2).to_csv(index=False).encode("utf-8")
    res_bad_arm = client.post(
        "/api/v1/experiment/analyze",
        files={"file": ("bad_arm.csv", bad_arm, "text/csv")},
        data={"outcome_col": "revenue", "treatment_col": "treatment"},
    )
    assert res_bad_arm.status_code == 400

    res_bad_csv = client.post(
        "/api/v1/experiment/analyze",
        files={"file": ("bad.bin", b"\xff\xfe\x00\x01", "text/csv")},
    )
    assert res_bad_csv.status_code == 400


def test_aa_peeking_trajectory_varies_by_dataset() -> None:
    df_a = generate_causal_dataset(n=1000, seed=11)
    df_b = generate_causal_dataset(n=1400, seed=22)
    feats = ["recency_days", "history_spend", "engagement_score", "tenure_months"]

    snap_a = evaluate_dataset_snapshot(
        dataset_id="ds_a",
        title="Dataset A",
        subtitle="A",
        df=df_a,
        feature_cols=feats,
        outcome_col="revenue",
        default_offer_cost=4.0,
        n_splits=2,
        n_bootstrap=10,
        seed=42,
    )
    snap_b = evaluate_dataset_snapshot(
        dataset_id="ds_b",
        title="Dataset B",
        subtitle="B",
        df=df_b,
        feature_cols=feats,
        outcome_col="revenue",
        default_offer_cost=4.0,
        n_splits=2,
        n_bootstrap=10,
        seed=42,
    )

    pts_a = snap_a["aa_peeking_trajectory"]["points"]
    pts_b = snap_b["aa_peeking_trajectory"]["points"]
    assert [p["step_n"] for p in pts_a] != [p["step_n"] for p in pts_b]
    assert [p["naive_p_value"] for p in pts_a] != [p["naive_p_value"] for p in pts_b]


def test_cli_analyze_command(tmp_path: Path) -> None:
    df = generate_causal_dataset(n=1000, seed=9)
    csv_file = tmp_path / "sample.csv"
    df.to_csv(csv_file, index=False)

    runner = CliRunner()
    res = runner.invoke(
        cli_app,
        ["analyze", str(csv_file), "--outcome", "revenue", "--pre-outcome", "pre_outcome"],
    )
    assert res.exit_code == 0
    assert "SRM=PASS" in res.stdout
