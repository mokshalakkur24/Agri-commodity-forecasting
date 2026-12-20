import pandas as pd

from agriforecast.config import DISTRICT_COORDS, DISTRICT_NAME_MAP
from agriforecast.data import PRICE_MAX, clean, load_raw


def test_every_raw_district_is_mapped_and_has_coordinates():
    raw = load_raw()
    assert set(raw["district_raw"]) <= set(DISTRICT_NAME_MAP)
    assert set(DISTRICT_NAME_MAP.values()) <= set(DISTRICT_COORDS)


def test_cleaning_keeps_all_districts(daily):
    # The old notebooks lost 14 of 24 districts in the weather join
    assert daily["district"].nunique() == 24
    assert len(daily) > 0.99 * len(load_raw())


def test_obvious_typos_are_removed(daily):
    assert daily["modal_price"].max() <= PRICE_MAX
    assert (daily["modal_price"] < 61_000).all()


def test_modal_price_between_min_and_max(daily):
    assert (daily["min_price"] <= daily["modal_price"]).all()
    assert (daily["modal_price"] <= daily["max_price"]).all()


def test_dates_parsed_with_explicit_format(daily):
    assert daily["date"].min() == pd.Timestamp("2020-01-01")
    assert daily["date"].max() == pd.Timestamp("2025-10-27")


def test_unknown_district_raises():
    bad = load_raw().head(3).copy()
    bad["district_raw"] = "Atlantis"
    try:
        clean(bad)
    except ValueError as exc:
        assert "Atlantis" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_monthly_has_one_row_per_series_month(monthly):
    assert not monthly.duplicated(["series_id", "month"]).any()
