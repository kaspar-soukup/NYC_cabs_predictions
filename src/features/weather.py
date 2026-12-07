"""Prepare Central Park routine ASOS weather reports for previous-hour joins."""

import pandas as pd


def previous_hour_weather(path):
    """Map the latest report in each UTC hour to the next target hour.

    The report's delivery time is not known; the user accepts assuming it was
    available at the cutoff. Precipitation is the station's rolling hour.
    """
    reports = pd.read_csv(path, comment="#", dtype={"p01i": "string"})
    required = {"station", "valid", "tmpc", "p01i"}
    if not required.issubset(reports.columns) or not reports["station"].eq("NYC").all():
        raise ValueError("Expected Central Park NYC ASOS reports with timestamps and weather")
    reports["weather_observed_utc"] = pd.to_datetime(reports["valid"], utc=True, errors="raise")
    if reports["weather_observed_utc"].duplicated().any():
        raise ValueError("Duplicate weather observation timestamps")
    reports = reports.sort_values("weather_observed_utc")
    reports["hour_utc"] = reports["weather_observed_utc"].dt.floor("h") + pd.Timedelta(hours=1)
    reports = reports.drop_duplicates("hour_utc", keep="last").copy()
    reports["temperature_c_lag1"] = pd.to_numeric(reports["tmpc"], errors="coerce")
    # Trace has no exact numerical value; preserve it as missing, not zero.
    reports["precipitation_mm_lag1"] = pd.to_numeric(reports["p01i"], errors="coerce") * 25.4
    return reports[["hour_utc", "weather_observed_utc", "temperature_c_lag1", "precipitation_mm_lag1"]]


def weather_coverage(weather, hours):
    """Report absent reports and variable-level missingness without filling gaps."""
    grid = pd.DataFrame({"hour_utc": pd.to_datetime(hours, utc=True).unique()})
    weather = weather.copy()
    weather["hour_utc"] = pd.to_datetime(weather["hour_utc"], utc=True)
    joined = grid.merge(weather, on="hour_utc", how="left", validate="one_to_one")
    return {column: int(joined[column].isna().sum()) for column in
            ("weather_observed_utc", "temperature_c_lag1", "precipitation_mm_lag1")}
