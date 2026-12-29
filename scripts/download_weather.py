"""Download daily weather for every district from the free Open-Meteo archive.

Open-Meteo needs no API key and is free for non-commercial use
(https://open-meteo.com). Run once from the project root:

    python scripts/download_weather.py

It writes data/external/weather_daily.csv with one row per district per day:
    district, date, rain_mm, temp_mean_c, humidity_mean

Then retrain with weather features (picked up automatically):

    python -m agriforecast.train
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agriforecast.config import DISTRICT_COORDS, WEATHER_FILE  # noqa: E402

API_URL = "https://archive-api.open-meteo.com/v1/archive"
DAILY_VARS = ["precipitation_sum", "temperature_2m_mean", "relative_humidity_2m_mean"]


def parse_response(payload: dict, district: str) -> pd.DataFrame:
    """Turn one Open-Meteo JSON response into tidy rows."""
    daily = payload["daily"]
    return pd.DataFrame(
        {
            "district": district,
            "date": daily["time"],
            "rain_mm": daily["precipitation_sum"],
            "temp_mean_c": daily["temperature_2m_mean"],
            "humidity_mean": daily["relative_humidity_2m_mean"],
        }
    )


def fetch_district(district: str, lat: float, lon: float, start: str, end: str) -> pd.DataFrame:
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start,
        "end_date": end,
        "daily": ",".join(DAILY_VARS),
        "timezone": "Asia/Kolkata",
    }
    for attempt in range(3):
        try:
            r = requests.get(API_URL, params=params, timeout=60)
            r.raise_for_status()
            return parse_response(r.json(), district)
        except requests.RequestException as exc:
            if attempt == 2:
                raise
            print(f"  retrying {district} after error: {exc}")
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("unreachable")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--start", default="2019-01-01")
    # the archive lags real time by a few days
    parser.add_argument("--end", default=str(date.today() - timedelta(days=7)))
    parser.add_argument("--out", default=str(WEATHER_FILE))
    args = parser.parse_args()

    frames = []
    for i, (district, (lat, lon)) in enumerate(DISTRICT_COORDS.items(), start=1):
        print(f"[{i}/{len(DISTRICT_COORDS)}] {district} ({lat}, {lon})")
        frames.append(fetch_district(district, lat, lon, args.start, args.end))
        time.sleep(1)  # be polite to the free API

    out = pd.concat(frames, ignore_index=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"Saved {len(out):,} rows to {args.out}")


if __name__ == "__main__":
    main()
