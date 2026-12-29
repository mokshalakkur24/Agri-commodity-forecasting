import numpy as np
import pandas as pd

from agriforecast.features import build_features, feature_columns, monthly_weather


def test_no_future_information_in_features(monthly):
    """Changing prices AFTER month c must not change any feature at month <= c."""
    cutoff = pd.Period("2023-06", "M")
    base = build_features(monthly)

    tampered = monthly.copy()
    future = tampered["month"] > cutoff
    tampered.loc[future, ["price", "min_price", "max_price"]] *= 3.0
    tampered.loc[future, "n_days"] += 7
    changed = build_features(tampered)

    cols = feature_columns(base)
    a = base[base["feature_month"] <= cutoff].set_index(["series_id", "feature_month"])[cols]
    b = changed[changed["feature_month"] <= cutoff].set_index(["series_id", "feature_month"])[cols]
    pd.testing.assert_frame_equal(a.sort_index(), b.sort_index())


def test_target_is_next_month(monthly):
    table = build_features(monthly)
    row = table[table["target_price"].notna()].iloc[100]
    nxt = monthly[(monthly["series_id"] == row["series_id"])
                  & (monthly["month"] == row["feature_month"] + 1)]
    assert len(nxt) == 1
    assert np.isclose(nxt["price"].iloc[0], row["target_price"])
    assert np.isclose(row["y"], np.log(row["target_price"] / row["last_price"]))


def test_extend_to_creates_forecast_rows(monthly):
    last = monthly["month"].max()
    table = build_features(monthly, extend_to=last)
    live = table[table["feature_month"] == last]
    assert len(live) > 0
    assert live["target_price"].isna().all()


def test_weather_features_join_on_district_and_month(monthly):
    dates = pd.date_range("2019-01-01", "2025-12-31", freq="D")
    rows = []
    for d in monthly["district"].unique():
        rows.append(pd.DataFrame({"district": d, "date": dates, "rain_mm": 1.0,
                                  "temp_mean_c": 25.0, "humidity_mean": 70.0}))
    w = monthly_weather(pd.concat(rows))
    table = build_features(monthly, w)
    assert "rain_mm_m" in feature_columns(table)
    jan = table[table["feature_month"] == pd.Period("2024-01", "M")]
    assert (jan["rain_mm_m"] == 31.0).all()
    assert (jan["rain_mm_3m"] == 31.0 + 31.0 + 30.0).all()  # Nov + Dec + Jan
