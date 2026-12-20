"""Loading and cleaning the raw Agmarknet price data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_RAW, DISTRICT_NAME_MAP, RAW_COLUMNS

# A price more than this many times above (or below) the median of its own
# market + variety series is treated as a data-entry error.
OUTLIER_FACTOR = 4.0

# Hard limits in Rs/quintal. Premium basmati reaches about Rs 17,000 in this
# data; anything far outside this range is a typo (e.g. Rs 61,899 for coarse
# boiled rice, which has only one record so the series rule can't catch it).
PRICE_MIN, PRICE_MAX = 500.0, 25_000.0


def load_raw(path: str | Path = DATA_RAW) -> pd.DataFrame:
    """Read the Agmarknet CSV export and give columns short snake_case names."""
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    keep = [c for c in RAW_COLUMNS if c in df.columns]
    return df[keep].rename(columns=RAW_COLUMNS)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Return a clean, de-duplicated daily price table.

    Steps:
      1. Parse dates with an explicit format (the old notebooks let pandas guess).
      2. Map district names to their official spelling.
      3. Drop impossible rows (modal outside min..max or outside PRICE_MIN..PRICE_MAX).
      4. Drop extreme outliers relative to each market + variety series.
      5. Remove exact duplicates.
    """
    out = df.copy()

    out["date"] = pd.to_datetime(out["date"], format="%d-%b-%y", errors="coerce")
    out = out.dropna(subset=["date"])

    unknown = sorted(set(out["district_raw"]) - set(DISTRICT_NAME_MAP))
    if unknown:
        raise ValueError(
            f"Unknown district names {unknown}. Add them to DISTRICT_NAME_MAP in config.py."
        )
    out["district"] = out["district_raw"].map(DISTRICT_NAME_MAP)

    for col in ["market", "variety", "grade"]:
        out[col] = out[col].astype(str).str.strip()

    price_cols = ["min_price", "max_price", "modal_price"]
    out[price_cols] = out[price_cols].apply(pd.to_numeric, errors="coerce")
    out = out.dropna(subset=price_cols)
    valid = (
        out["modal_price"].between(PRICE_MIN, PRICE_MAX)
        & (out["min_price"] <= out["modal_price"])
        & (out["modal_price"] <= out["max_price"])
    )
    out = out[valid]

    out["series_id"] = out["district"] + " | " + out["market"] + " | " + out["variety"]

    series_median = out.groupby("series_id")["modal_price"].transform("median")
    ratio = out["modal_price"] / series_median
    out = out[(ratio <= OUTLIER_FACTOR) & (ratio >= 1 / OUTLIER_FACTOR)]

    out = out.drop_duplicates(subset=["series_id", "grade", "date"])

    cols = ["date", "district", "market", "variety", "grade", "series_id",
            "min_price", "max_price", "modal_price"]
    if "arrivals_tonnes" in out.columns:
        cols.append("arrivals_tonnes")
    return out[cols].sort_values(["series_id", "date"]).reset_index(drop=True)


def to_monthly(daily: pd.DataFrame) -> pd.DataFrame:
    """Average daily prices to one row per series per month.

    Market reports are irregular (some markets report daily, some a few times
    a month), so monthly averages are far more reliable to forecast.
    """
    d = daily.copy()
    d["month"] = d["date"].dt.to_period("M")
    agg = {
        "modal_price": "mean",
        "min_price": "mean",
        "max_price": "mean",
        "date": "nunique",
    }
    if "arrivals_tonnes" in d.columns:
        agg["arrivals_tonnes"] = "sum"
    monthly = (
        d.groupby(["series_id", "district", "market", "variety", "month"], observed=True)
        .agg(agg)
        .rename(columns={"modal_price": "price", "date": "n_days"})
        .reset_index()
    )
    monthly["price"] = monthly["price"].round(2)
    return monthly.sort_values(["series_id", "month"]).reset_index(drop=True)


def summary(daily: pd.DataFrame) -> dict:
    """Small dictionary describing the cleaned data (used in the README / app)."""
    return {
        "rows": int(len(daily)),
        "districts": int(daily["district"].nunique()),
        "markets": int(daily["market"].nunique()),
        "varieties": int(daily["variety"].nunique()),
        "series": int(daily["series_id"].nunique()),
        "start": str(daily["date"].min().date()),
        "end": str(daily["date"].max().date()),
        "median_price": float(np.median(daily["modal_price"])),
    }
