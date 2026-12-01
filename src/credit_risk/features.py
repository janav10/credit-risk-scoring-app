"""Build the applicant-level feature table from the Home Credit CSVs.

    python -m credit_risk.features
"""
from __future__ import annotations

import time
from pathlib import Path

import duckdb
import pandas as pd

from .config import CATEGORICAL, FEATURES_PATH, ID_COL, RAW_DIR, REQUIRED_FILES, TARGET

SQL_PATH = Path(__file__).with_name("features.sql")


def check_raw_files(raw_dir: Path = RAW_DIR) -> None:
    missing = [f for f in REQUIRED_FILES if not (raw_dir / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing {missing} in {raw_dir}.\n"
            "Download the Home Credit data from Kaggle (see README > Get the data)."
        )


def build_features(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    check_raw_files(raw_dir)
    con = duckdb.connect()
    con.execute(SQL_PATH.read_text().replace("{raw}", raw_dir.as_posix()))
    df = con.execute("SELECT * FROM features").df()
    for c in df.columns:
        if c in CATEGORICAL:
            df[c] = df[c].astype("category")
        elif c not in (ID_COL, TARGET):
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    df[TARGET] = df[TARGET].astype(int)
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in (ID_COL, TARGET)]


def main(raw_dir: Path = RAW_DIR, out: Path = FEATURES_PATH) -> pd.DataFrame:
    t0 = time.time()
    df = build_features(raw_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"Built {len(feature_columns(df))} features for {len(df):,} applicants "
          f"in {time.time() - t0:.0f}s -> {out}")
    return df


if __name__ == "__main__":
    main()
