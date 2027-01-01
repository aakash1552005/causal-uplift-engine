"""Rich Typer CLI for Causal Uplift & Experimentation Engine."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import pandas as pd
import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from causal_uplift_engine.benchmarks import generate_all_snapshots
from causal_uplift_engine.experiment.analyzer import analyze_experiment

app = typer.Typer(help="Unified A/B Experimentation & Cost-Aware Causal Uplift Engine")
console = Console()


@app.command()
def benchmark(
    output: Annotated[
        Path,
        typer.Option("--output", "-o", help="Path to write JSON benchmark snapshots"),
    ] = Path("dashboard/src/data/snapshots.json"),
    download_criteo: Annotated[
        bool,
        typer.Option(
            "--download-criteo",
            help="Download Criteo Uplift v2.1 (~280MB) and evaluate with DuckDB",
        ),
    ] = False,
) -> None:
    """Run reproducible Causal ML & Experimentation benchmarks and export JSON."""
    payload = generate_all_snapshots(output_path=output, download_criteo=download_criteo)
    for key, ds in payload["datasets"].items():
        table = Table(title=f"{ds['title']} ({key})")
        table.add_column("Model", style="bold")
        table.add_column("Qini", justify="right")
        table.add_column("95% CI", justify="right")
        table.add_column("AUCC", justify="right")
        table.add_column("ERUPT Net", justify="right")
        table.add_column("Cal MAE", justify="right")
        for row in ds["models"]:
            table.add_row(
                row["model_name"],
                f"{row['qini']:.4f}",
                f"[{row['qini_ci_low']:.4f}, {row['qini_ci_high']:.4f}]",
                f"{row['aucc']:.4f}",
                f"${row['erupt_net_value']:,.0f}",
                f"{row['decile_calibration_mae']:.4f}",
            )
        console.print(table)
    console.print(f"[green]Exported snapshots cleanly to {output}[/green]")


@app.command()
def analyze(
    csv_path: Annotated[Path, typer.Argument(exists=True, readable=True)],
    outcome_col: Annotated[str, typer.Option("--outcome")] = "outcome",
    treatment_col: Annotated[str, typer.Option("--treatment")] = "treatment",
    pre_outcome_col: Annotated[str | None, typer.Option("--pre-outcome")] = None,
) -> None:
    """Audit SRM, Covariate Balance, CUPED/CUPAC variance reduction & mSPRT on a CSV."""
    df = pd.read_csv(csv_path)
    num_cols = [
        c
        for c in df.select_dtypes(include=["number"]).columns
        if c not in {outcome_col, treatment_col, pre_outcome_col}
    ][:8]
    slice_cols = [
        c for c in df.select_dtypes(exclude=["number", "bool", "datetime"]).columns
    ][:2]
    report = analyze_experiment(
        df,
        outcome_col=outcome_col,
        treatment_col=treatment_col,
        pre_outcome_col=pre_outcome_col,
        feature_cols=num_cols,
        slice_cols=slice_cols,
    )
    console.print(
        f"N={report.n_total} | SRM={'PASS' if report.srm.passed else 'FAIL'} "
        f"(p={report.srm.p_value:.4g}) | Balance max|SMD|={report.balance.max_abs_smd:.3f}"
    )
    console.print(
        f"Raw ATE={report.raw_estimate.ate:+.4f} (SE={report.raw_estimate.se:.4f}) -> "
        f"CUPAC ATE={report.cupac.ate:+.4f} (SE={report.cupac.se:.4f}, "
        f"-{report.cupac.variance_reduction_pct:.1f}% var)"
    )


@app.command()
def serve(
    host: Annotated[str, typer.Option("--host")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port")] = 8000,
) -> None:
    """Run the FastAPI Decision Engine server."""
    uvicorn.run("causal_uplift_engine.api.app:app", host=host, port=port, reload=False)
