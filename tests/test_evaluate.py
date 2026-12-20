import numpy as np
import pandas as pd

from agriforecast.evaluate import (
    add_rolling_intervals, conformal_quantile, metrics, rolling_backtest,
)
from agriforecast.features import build_features
from agriforecast.models import NaiveForecaster


class SpyForecaster(NaiveForecaster):
    """Records the latest target month it was trained on."""

    def __init__(self):
        super().__init__("spy")
        self.seen = []

    def fit(self, table):
        self.seen.append(table["target_month"].max())
        return self


def test_backtest_only_trains_on_the_past(monthly):
    table = build_features(monthly)
    spy = SpyForecaster()
    preds = rolling_backtest(spy, table, start="2024-01")
    test_months = sorted(preds["target_month"].unique())
    assert len(spy.seen) == len(test_months)
    for trained_until, test_month in zip(spy.seen, test_months):
        assert trained_until < test_month


def test_naive_scores_exactly_one_against_itself(monthly):
    preds = rolling_backtest(NaiveForecaster("naive"), build_features(monthly), start="2024-01")
    assert np.isclose(metrics(preds)["MAE_vs_naive"], 1.0)


def test_conformal_quantile():
    errs = np.arange(1, 101) / 100  # 0.01 .. 1.00
    q = conformal_quantile(errs, 0.8)
    assert 0.80 <= q <= 0.82


def test_rolling_intervals_use_only_earlier_months():
    months = pd.period_range("2024-01", periods=6, freq="M")
    df = pd.DataFrame({
        "target_month": np.repeat(months, 40),
        "prediction": 100.0,
        "target_price": 100.0 * np.exp(np.tile(np.linspace(-0.1, 0.1, 40), 6)),
    })
    out = add_rolling_intervals(df, 0.8)
    first = out[out["target_month"] == months[0]]
    assert first["lower"].isna().all()  # nothing earlier to calibrate on
    assert out[out["target_month"] == months[-1]]["lower"].notna().all()
