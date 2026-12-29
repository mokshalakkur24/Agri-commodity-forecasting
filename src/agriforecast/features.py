"""Leak-free features for forecasting next month's price.

Every row describes one series (district | market | variety) at a
*feature month* t and predicts the average modal price in month t+1.
All features use data from month t or earlier only, so the model never sees
the future. ``tests/test_features.py`` checks this property.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CATEGORICAL_FEATURES = ["district", "market", "variety"]

PRICE_FEATURES = [
    "last_price",            # most recent observed monthly price (<= t)
    "months_since_obs",      # how stale last_price is
    "lag_1", "lag_2", "lag_3",
    "lag_same_month_last_year",
    "roll_mean_3", "roll_mean_6", "roll_mean_12",
    "roll_std_6",
    "change_3m",             # % change of last_price over 3 months
    "spread",                # (max - min) / modal at t: market disagreement
    "n_days",                # number of reporting days in month t
    "market_momentum",       # average 1-month change across ALL series at t
    "district_momentum",     # same, within the district
    "target_month_sin", "target_month_cos",
]

WEATHER_FEATURES = ["rain_mm_m", "rain_mm_3m", "temp_mean_m", "humidity_mean_m"]
ARRIVAL_FEATURES = ["arrivals_m", "arrivals_change_3m"]


def _complete_grid(monthly: pd.DataFrame) -> pd.DataFrame:
    """One row per series per month between its first and last observation."""
    frames = []
    meta_cols = ["series_id", "district", "market", "variety"]
    for sid, g in monthly.groupby("series_id", sort=False):
        months = pd.period_range(g["month"].min(), g["month"].max(), freq="M")
        full = pd.DataFrame({"month": months})
        for col in meta_cols:
            full[col] = g[col].iloc[0]
        full = full.merge(g.drop(columns=meta_cols[1:]), on=["series_id", "month"], how="left")
        frames.append(full)
    return pd.concat(frames, ignore_index=True)


def build_features(
    monthly: pd.DataFrame,
    weather_monthly: pd.DataFrame | None = None,
    extend_to: pd.Period | None = None,
) -> pd.DataFrame:
    """Build the modelling table.

    Parameters
    ----------
    monthly
        Output of :func:`agriforecast.data.to_monthly`.
    weather_monthly
        Optional output of :func:`monthly_weather` (district, month, weather cols).
    extend_to
        If given, every still-active series is extended up to this month so a
        forecast row exists for the month after it (used for live forecasts).

    Returns
    -------
    DataFrame with identifiers, ``feature_month``, ``target_month``, the
    features, ``target_price`` (NaN when not observed) and ``y`` (log change).
    """
    grid = _complete_grid(monthly)

    if extend_to is not None:
        extra = []
        for sid, g in grid.groupby("series_id", sort=False):
            last = g["month"].max()
            if last < extend_to:
                months = pd.period_range(last + 1, extend_to, freq="M")
                add = pd.DataFrame({"month": months})
                for col in ["series_id", "district", "market", "variety"]:
                    add[col] = g[col].iloc[0]
                extra.append(add)
        if extra:
            grid = pd.concat([grid, *extra], ignore_index=True)

    grid = grid.sort_values(["series_id", "month"]).reset_index(drop=True)
    g = grid.groupby("series_id", sort=False)
    price = grid["price"]

    out = grid[["series_id", "district", "market", "variety", "month"]].copy()
    out = out.rename(columns={"month": "feature_month"})
    out["target_month"] = out["feature_month"] + 1

    # --- price history (all <= t) -------------------------------------------
    out["lag_1"] = price
    out["lag_2"] = g["price"].shift(1)
    out["lag_3"] = g["price"].shift(2)
    # target is t+1, so "same month last year" is t+1-12 = t-11
    out["lag_same_month_last_year"] = g["price"].shift(11)

    last_price = g["price"].ffill()
    out["last_price"] = last_price
    obs_month = grid["month"].where(price.notna())
    last_obs_month = obs_month.groupby(grid["series_id"]).ffill()
    out["months_since_obs"] = [
        (m - lo).n if pd.notna(lo) else np.nan
        for m, lo in zip(grid["month"], last_obs_month)
    ]

    for w in (3, 6, 12):
        out[f"roll_mean_{w}"] = g["price"].transform(
            lambda s, w=w: s.rolling(w, min_periods=1).mean()
        )
    out["roll_std_6"] = g["price"].transform(lambda s: s.rolling(6, min_periods=2).std())

    lp_3 = last_price.groupby(grid["series_id"]).shift(3)
    out["change_3m"] = last_price / lp_3 - 1

    out["spread"] = (grid["max_price"] - grid["min_price"]) / grid["price"]
    out["n_days"] = grid["n_days"].fillna(0)

    # --- cross-series momentum (still <= t) ----------------------------------
    log_lp = np.log(last_price)
    step = log_lp - log_lp.groupby(grid["series_id"]).shift(1)
    step = step.where(price.notna())  # only count real observations
    tmp = pd.DataFrame({"month": grid["month"], "district": grid["district"], "step": step})
    out["market_momentum"] = tmp.groupby("month")["step"].transform("mean").values
    out["district_momentum"] = tmp.groupby(["district", "month"])["step"].transform("mean").values

    tm = out["target_month"].dt.month
    out["target_month_sin"] = np.sin(2 * np.pi * tm / 12)
    out["target_month_cos"] = np.cos(2 * np.pi * tm / 12)

    # --- optional arrivals -----------------------------------------------------
    if "arrivals_tonnes" in grid.columns:
        arr = grid["arrivals_tonnes"]
        out["arrivals_m"] = arr
        arr_ff = arr.groupby(grid["series_id"]).ffill()
        out["arrivals_change_3m"] = arr_ff / arr_ff.groupby(grid["series_id"]).shift(3) - 1

    # --- optional weather (district level, month t) ----------------------------
    if weather_monthly is not None:
        w = weather_monthly.rename(columns={"month": "feature_month"})
        out = out.merge(w, on=["district", "feature_month"], how="left")

    # --- target -----------------------------------------------------------------
    target = g["price"].shift(-1)
    out["target_price"] = target.values
    out["y"] = np.log(out["target_price"] / out["last_price"])

    # rows with no history at all can't be used
    out = out[out["last_price"].notna()].reset_index(drop=True)
    return out


def feature_columns(table: pd.DataFrame) -> list[str]:
    """Numeric feature columns present in ``table`` (weather/arrivals if available)."""
    cols = [c for c in PRICE_FEATURES if c in table.columns]
    cols += [c for c in ARRIVAL_FEATURES if c in table.columns]
    cols += [c for c in WEATHER_FEATURES if c in table.columns]
    return cols


def monthly_weather(daily_weather: pd.DataFrame) -> pd.DataFrame:
    """Turn daily district weather into monthly features.

    Expects columns: district, date, rain_mm, temp_mean_c, humidity_mean
    (the format written by ``scripts/download_weather.py``).
    """
    w = daily_weather.copy()
    w["date"] = pd.to_datetime(w["date"])
    w["month"] = w["date"].dt.to_period("M")
    m = (
        w.groupby(["district", "month"])
        .agg(
            rain_mm_m=("rain_mm", "sum"),
            temp_mean_m=("temp_mean_c", "mean"),
            humidity_mean_m=("humidity_mean", "mean"),
        )
        .reset_index()
        .sort_values(["district", "month"])
    )
    m["rain_mm_3m"] = m.groupby("district")["rain_mm_m"].transform(
        lambda s: s.rolling(3, min_periods=1).sum()
    )
    return m
