"""Real benchmark dataset loaders: Hillstrom (64k), Criteo Uplift v2 (14M via DuckDB), and CSV."""

from __future__ import annotations

from pathlib import Path
from urllib.request import urlretrieve

import duckdb
import numpy as np
import pandas as pd

HILLSTROM_URLS = (
    "https://raw.githubusercontent.com/W-Tran/uplift-modelling/master/data/hillstrom/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv",
    "http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv",
)

CRITEO_UPLIFT_URL = (
    "https://huggingface.co/datasets/criteo/criteo-uplift/resolve/main/"
    "criteo-research-uplift-v2.1.csv.gz"
)


def default_data_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "data"


def load_hillstrom(
    *,
    data_dir: Path | None = None,
    treatment_mode: str = "any_email",
    download_if_missing: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    """Load and featurize the Kevin Hillstrom MineThatData E-Mail Analytics dataset (64,000 rows).

    treatment_mode:
      - 'any_email': binary 1 (Mens or Womens E-Mail) vs 0 (No E-Mail)
      - 'womens': binary 1 (Womens E-Mail) vs 0 (No E-Mail), filtering out Mens
      - 'mens': binary 1 (Mens E-Mail) vs 0 (No E-Mail), filtering out Womens
      - 'multi_arm': 0=No E-Mail, 1=Mens E-Mail, 2=Womens E-Mail
    """
    target_dir = data_dir or default_data_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    csv_path = target_dir / "hillstrom.csv"

    if not csv_path.exists():
        if not download_if_missing:
            raise FileNotFoundError(f"Hillstrom CSV not found at {csv_path}")
        last_err: Exception | None = None
        for url in HILLSTROM_URLS:
            try:
                urlretrieve(url, csv_path)  # noqa: S310 - public dataset URL
                break
            except Exception as exc:  # pragma: no cover - network fallback
                last_err = exc
        if not csv_path.exists():
            raise RuntimeError(f"Unable to download Hillstrom dataset: {last_err}")

    df = pd.read_csv(csv_path)

    # Encode treatment cleanly according to mode
    if treatment_mode == "any_email":
        df["treatment"] = (df["segment"] != "No E-Mail").astype(int)
    elif treatment_mode == "womens":
        df = df[df["segment"].isin(["No E-Mail", "Womens E-Mail"])].copy()
        df["treatment"] = (df["segment"] == "Womens E-Mail").astype(int)
    elif treatment_mode == "mens":
        df = df[df["segment"].isin(["No E-Mail", "Mens E-Mail"])].copy()
        df["treatment"] = (df["segment"] == "Mens E-Mail").astype(int)
    elif treatment_mode == "multi_arm":
        arm_map = {"No E-Mail": 0, "Mens E-Mail": 1, "Womens E-Mail": 2}
        df["treatment"] = df["segment"].map(arm_map).astype(int)
    else:
        raise ValueError(f"Unsupported treatment_mode: {treatment_mode}")

    # One-hot encode low-cardinality categoricals deterministically
    df["zip_urban"] = (df["zip_code"] == "Urban").astype(float)
    df["zip_suburban"] = (df["zip_code"] == "Suburban").astype(float)
    df["channel_phone"] = (df["channel"] == "Phone").astype(float)
    df["channel_web"] = (df["channel"] == "Web").astype(float)
    df["channel_multi"] = (df["channel"] == "Multichannel").astype(float)
    df["history_log"] = np.log1p(df["history"].to_numpy(dtype=float))

    feature_cols = [
        "recency",
        "history",
        "history_log",
        "mens",
        "womens",
        "newbie",
        "zip_urban",
        "zip_suburban",
        "channel_phone",
        "channel_web",
        "channel_multi",
    ]
    return df.reset_index(drop=True), feature_cols


def query_criteo_with_duckdb(
    *,
    criteo_path: Path | None = None,
    sample_rows: int = 300_000,
    download_if_missing: bool = False,
) -> tuple[pd.DataFrame, list[str], dict[str, float]]:
    """Use DuckDB out-of-core streaming to summarize the full Criteo Uplift file and sample rows.

    Returns `(sampled_df, feature_cols, full_corpus_stats)` without loading 13.98M rows into RAM.
    """
    target_path = criteo_path or (default_data_dir() / "criteo-research-uplift-v2.1.csv.gz")
    if not target_path.exists():
        parquet_path = default_data_dir() / "criteo_uplift.parquet"
        if parquet_path.exists():
            target_path = parquet_path
        elif download_if_missing:  # pragma: no cover - large 280MB download
            target_path.parent.mkdir(parents=True, exist_ok=True)
            urlretrieve(CRITEO_UPLIFT_URL, target_path)  # noqa: S310
        else:
            raise FileNotFoundError(f"Criteo dataset not found at {target_path}")

    path_sql = str(target_path).replace("\\", "/").replace("'", "''")
    con = duckdb.connect()
    try:
        agg = con.execute(
            f"""
            SELECT
                COUNT(*)::BIGINT AS total_rows,
                AVG(treatment)::DOUBLE AS treatment_rate,
                AVG(conversion)::DOUBLE AS conversion_rate,
                AVG(visit)::DOUBLE AS visit_rate,
                AVG(CASE WHEN treatment = 1 THEN conversion END)::DOUBLE AS trt_conv_rate,
                AVG(CASE WHEN treatment = 0 THEN conversion END)::DOUBLE AS ctrl_conv_rate,
                AVG(CASE WHEN treatment = 1 THEN visit END)::DOUBLE AS trt_visit_rate,
                AVG(CASE WHEN treatment = 0 THEN visit END)::DOUBLE AS ctrl_visit_rate
            FROM '{path_sql}'
            """
        ).fetchone()
        assert agg is not None
        full_stats = {
            "total_rows": float(agg[0]),
            "treatment_rate": float(agg[1]),
            "conversion_rate": float(agg[2]),
            "visit_rate": float(agg[3]),
            "conversion_ate": float(agg[4] - agg[5]),
            "visit_ate": float(agg[6] - agg[7]),
        }

        sampled_df = con.execute(
            f"""
            SELECT f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11,
                   treatment::INTEGER AS treatment,
                   conversion::INTEGER AS conversion,
                   visit::INTEGER AS visit,
                   exposure::INTEGER AS exposure
            FROM '{path_sql}'
            USING SAMPLE {int(sample_rows)} ROWS (reservoir, 42)
            """
        ).df()
    finally:
        con.close()

    feature_cols = [f"f{i}" for i in range(12)]
    return sampled_df, feature_cols, full_stats
