"""Honest evaluation: rolling-origin backtest, metrics and prediction intervals."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .models import Forecaster

# A series counts as "active" if it reported a price within the last
# ACTIVE_MAX_GAP months. Forecasts are only made (and scored) for active series,
# because a price from a year ago says little about next month.
ACTIVE_MAX_GAP = 2

# Moves smaller than this are treated as "flat" when scoring direction.
DIRECTION_THRESHOLD = 0.05
BIG_MOVE_THRESHOLD = 0.10


def usable(table: pd.DataFrame) -> pd.DataFrame:
    """Rows that can be trained on or scored: active series with a known target."""
    return table[(table["months_since_obs"] <= ACTIVE_MAX_GAP) & table["y"].notna()]


def rolling_backtest(
    model: Forecaster,
    table: pd.DataFrame,
    start: str,
    end: str | None = None,
) -> pd.DataFrame:
    """Expanding-window backtest, one target month at a time.

    For each target month m from ``start`` to ``end``:
      * train on every row whose target month is before m (only the past),
      * predict the rows whose target month is m.
    This mirrors real use: each month you retrain and forecast the next month.
    """
    data = usable(table)
    months = sorted(data["target_month"].unique())
    start_p = pd.Period(start, freq="M")
    end_p = pd.Period(end, freq="M") if end else months[-1]
    results = []
    for m in months:
        if m < start_p or m > end_p:
            continue
        train = data[data["target_month"] < m]
        test = data[data["target_month"] == m]
        if len(train) < 50 or test.empty:
            continue
        model.fit(train)
        pred = model.predict_price(test)
        results.append(
            test[["series_id", "district", "market", "variety", "feature_month",
                  "target_month", "last_price", "target_price"]].assign(
                model=model.name, prediction=pred
            )
        )
    return pd.concat(results, ignore_index=True)


def metrics(pred: pd.DataFrame) -> dict:
    """Error metrics for one model's backtest predictions."""
    actual = pred["target_price"].to_numpy()
    p = pred["prediction"].to_numpy()
    last = pred["last_price"].to_numpy()
    err = p - actual

    actual_move = actual / last - 1
    pred_move = p / last - 1
    moving = np.abs(actual_move) > DIRECTION_THRESHOLD
    direction = (
        float(np.mean(np.sign(pred_move[moving]) == np.sign(actual_move[moving])))
        if moving.any() else float("nan")
    )
    big = np.abs(actual_move) > BIG_MOVE_THRESHOLD

    return {
        "n": int(len(pred)),
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "MAPE_%": float(100 * np.mean(np.abs(err) / actual)),
        "MAE_vs_naive": float(np.mean(np.abs(err)) / np.mean(np.abs(last - actual))),
        "direction_hit_rate": direction,
        "MAE_on_big_moves": float(np.mean(np.abs(err[big]))) if big.any() else float("nan"),
        "n_big_moves": int(big.sum()),
    }


def metrics_table(predictions: pd.DataFrame, period: str) -> pd.DataFrame:
    rows = []
    for name, g in predictions.groupby("model"):
        rows.append({"period": period, "model": name, **metrics(g)})
    return pd.DataFrame(rows).sort_values("MAE").reset_index(drop=True)


def conformal_quantile(log_abs_errors: np.ndarray, coverage: float) -> float:
    """Split-conformal quantile with the finite-sample correction."""
    errs = np.sort(np.asarray(log_abs_errors, dtype=float))
    n = len(errs)
    if n == 0:
        return float("nan")
    k = int(np.ceil((n + 1) * coverage)) - 1
    return float(errs[min(max(k, 0), n - 1)])


def add_rolling_intervals(pred: pd.DataFrame, coverage: float = 0.8) -> pd.DataFrame:
    """Prediction intervals that only use errors from earlier months.

    For each target month, the interval half-width (in log space) is the
    conformal quantile of the absolute log errors of all previous months.
    So the reported coverage on the test period is an honest, out-of-sample
    number.
    """
    pred = pred.sort_values("target_month").copy()
    pred["log_abs_err"] = np.abs(np.log(pred["target_price"] / pred["prediction"]))
    lows, highs = [], []
    for m, g in pred.groupby("target_month", sort=True):
        past = pred.loc[pred["target_month"] < m, "log_abs_err"].to_numpy()
        q = conformal_quantile(past, coverage) if len(past) >= 30 else np.nan
        lows.append(g["prediction"] * np.exp(-q))
        highs.append(g["prediction"] * np.exp(q))
    pred["lower"] = pd.concat(lows)
    pred["upper"] = pd.concat(highs)
    return pred


def interval_coverage(pred: pd.DataFrame) -> dict:
    p = pred.dropna(subset=["lower", "upper"])
    inside = (p["target_price"] >= p["lower"]) & (p["target_price"] <= p["upper"])
    width = (p["upper"] - p["lower"]) / p["prediction"]
    return {
        "n": int(len(p)),
        "coverage": float(inside.mean()) if len(p) else float("nan"),
        "mean_relative_width": float(width.mean()) if len(p) else float("nan"),
    }
