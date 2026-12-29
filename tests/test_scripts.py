import pandas as pd

from download_weather import parse_response
from foundation_benchmark import contexts_for_month


def test_parse_open_meteo_response():
    payload = {"daily": {
        "time": ["2024-01-01", "2024-01-02"],
        "precipitation_sum": [0.0, 4.2],
        "temperature_2m_mean": [23.1, 24.0],
        "relative_humidity_2m_mean": [70, 65],
    }}
    df = parse_response(payload, "Mysuru")
    assert list(df.columns) == ["district", "date", "rain_mm", "temp_mean_c", "humidity_mean"]
    assert df["rain_mm"].tolist() == [0.0, 4.2]


def test_foundation_contexts_are_regular_and_past_only(monthly):
    sid = monthly["series_id"].value_counts().index[0]
    fm = pd.Period("2024-06", "M")
    rows = pd.DataFrame({"series_id": [sid], "feature_month": [fm]})
    ctx = contexts_for_month(monthly, rows)
    assert ctx["timestamp"].max() == fm.to_timestamp()
    steps = ctx["timestamp"].diff().dropna().dt.days
    assert steps.between(28, 31).all()
    assert ctx["target"].notna().all()
