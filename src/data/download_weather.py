"""Download hourly NYC weather (Central Park) from the Open-Meteo archive API.

Run from the repository root:

    python src/data/download_weather.py

Writes data/raw/weather/open_meteo_nyc_hourly.csv with UTC hours. Open-Meteo's
archive is reanalysis-based (ERA5 + local models), free, and needs no API key.
Each value describes the hour starting at `time`; precipitation and snowfall
are totals over the preceding hour (Open-Meteo convention), so they are known
at the end of the hour. Features use the value at t-1 only (see build_features).

Limitation: reanalysis is produced after the fact, so it is a proxy for the
weather observed at t-1 rather than strictly point-in-time data (docs/features.md).
"""
import json
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/raw/weather/open_meteo_nyc_hourly.csv"
LAT, LON = 40.7789, -73.9692  # Central Park
VARIABLES = ["temperature_2m", "precipitation", "rain", "snowfall", "relative_humidity_2m",
             "wind_speed_10m", "weather_code"]


def main():
    params = {"latitude": LAT, "longitude": LON, "start_date": "2022-11-30", "end_date": "2025-01-01",
              "hourly": ",".join(VARIABLES), "timezone": "GMT",
              "temperature_unit": "celsius", "precipitation_unit": "mm", "wind_speed_unit": "kmh"}
    url = "https://archive-api.open-meteo.com/v1/archive?" + urllib.parse.urlencode(params)
    with urllib.request.urlopen(url, timeout=120) as response:
        payload = json.load(response)
    frame = pd.DataFrame(payload["hourly"]).rename(columns={"time": "hour_utc"})
    frame["hour_utc"] = pd.to_datetime(frame["hour_utc"]).dt.tz_localize("UTC")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT, index=False)
    print(f"wrote {OUT.relative_to(ROOT)}: {len(frame)} hours, "
          f"{frame.hour_utc.min()} to {frame.hour_utc.max()}, missing values: {int(frame.isna().sum().sum())}")


if __name__ == "__main__":
    main()
