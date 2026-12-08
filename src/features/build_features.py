"""Build the shared, cutoff-safe feature tables from the hourly TLC table.

Run from the repository root:

    python -m src.features.build_features

Writes
  data/processed/features_v1_<target>.parquet  one row per (hour_utc, zone_id), per target
  data/processed/evaluation_rows_v1.parquet    rows for src.evaluate (all targets)

Column definitions and window choices: docs/features.md.

Forecast cutoff: the forecast for hour t uses completed activity through t-1,
so every trip-based feature is built from values shifted by at least 1 hour
within the zone. The hourly table is a complete UTC grid (every zone, every
hour), so shift(k) within a zone is exactly k elapsed hours, including across
daylight-saving changes. The repeated fall-back hour has missing counts; lags
that land on it stay missing and are imputed inside each model's training fold.

Weather is city-wide Central Park data from Open-Meteo
(src/data/download_weather.py). The forecast for hour t uses the weather row
stamped t-1 (temperature at t-1, precipitation during [t-2, t-1)), i.e. only
conditions observed before the cutoff, never forecasts.

Nearby-zone demand is the mean pickup count over a zone's adjacent zones
(src/features/zone_neighbors.py), lagged and rolled exactly like the zone's own
history.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from src.features.zone_neighbors import adjacency_matrix

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data/processed"
HOURLY = PROCESSED / "tlc_pickups_hourly.parquet"
LOOKUP = PROCESSED / "taxi_zone_lookup.csv"
WEATHER = ROOT / "data/raw/weather/open_meteo_nyc_hourly.csv"
VERSION = "v1"

# Target name -> source pickup column.
TARGETS = {"pickups": "pickups", "pickups_yellow": "pickups_yellow", "pickups_fhvhv": "pickups_fhvhv"}
# Other-service pickup columns used for the cross-service experiment.
OTHER_SERVICE = {"pickups_yellow": "pickups_fhvhv", "pickups_fhvhv": "pickups_yellow"}

LAGS = (1, 2, 3, 24, 168)
WINDOWS = (3, 6, 24, 168)
CATEGORICAL = ["zone_id", "borough", "hour_of_week", "month"]


def load_hourly():
    columns = ["hour_utc", "zone_id", "pickups", "pickups_yellow", "pickups_fhvhv",
               "dropoffs", "arrival_avg_duration_seconds"]
    df = pd.read_parquet(HOURLY, columns=columns)
    df["hour_utc"] = pd.to_datetime(df["hour_utc"]).dt.tz_localize("UTC")
    lookup = pd.read_csv(LOOKUP).rename(columns={"LocationID": "zone_id", "Borough": "borough"})
    df = df.merge(lookup[["zone_id", "borough"]], on="zone_id", how="left", validate="many_to_one")
    df["borough"] = df["borough"].fillna("Unknown")
    df = df.sort_values(["zone_id", "hour_utc"], ignore_index=True)
    counts = df.groupby("zone_id").size()
    if counts.nunique() != 1:
        raise ValueError("Hourly table is not a complete zone x hour grid; shift(k) would not equal k hours")
    return df


def calendar_features(hour_utc):
    local = hour_utc.dt.tz_convert("America/New_York")
    out = pd.DataFrame(index=hour_utc.index)
    out["hour"] = local.dt.hour.astype("int8")
    out["dow"] = local.dt.dayofweek.astype("int8")
    out["hour_of_week"] = (out["dow"].astype("int16") * 24 + out["hour"]).astype("int16")
    out["month"] = local.dt.month.astype("int8")
    out["is_weekend"] = (out["dow"] >= 5).astype("int8")
    dates = local.dt.tz_localize(None).dt.normalize()
    holidays = USFederalHolidayCalendar().holidays("2022-11-01", "2025-02-01")
    out["is_holiday"] = dates.isin(holidays).astype("int8")
    # Days adjacent to holidays (e.g. travel days) also behave differently.
    near = holidays.union(holidays - pd.Timedelta(days=1)).union(holidays + pd.Timedelta(days=1))
    out["is_near_holiday"] = (dates.isin(near) & (out["is_holiday"] == 0)).astype("int8")
    return out


def history_features(df, source, prefix):
    """Lags, rolling means and momentum of log1p(source), using hours <= t-1 only."""
    g = df.groupby("zone_id", sort=False)[source]
    log_counts = np.log1p(df[source].astype("float64"))
    lg = log_counts.groupby(df["zone_id"], sort=False)
    out = {}
    for k in LAGS:
        out[f"{prefix}_lag_{k}"] = lg.shift(k)
    past = g.shift(1)  # counts through t-1
    past_g = past.groupby(df["zone_id"], sort=False)
    for w in WINDOWS:
        mean = past_g.rolling(w, min_periods=max(1, w // 2)).mean().reset_index(level=0, drop=True)
        out[f"{prefix}_roll_{w}"] = np.log1p(mean)
    out[f"{prefix}_momentum"] = out[f"{prefix}_lag_1"] - out[f"{prefix}_lag_2"]
    # log((lag_1 + 1) / (rolling 24h mean + 1)): relative surge vs. the last day.
    out[f"{prefix}_ratio_1_24"] = out[f"{prefix}_lag_1"] - out[f"{prefix}_roll_24"]
    return pd.DataFrame(out).astype("float32")


def context_features(df, source):
    """Drop-offs, trip duration and borough demand, all from hours <= t-1."""
    zone = df["zone_id"]
    out = {}
    drop = np.log1p(df["dropoffs"].astype("float64")).groupby(zone, sort=False)
    out["dropoffs_lag_1"] = drop.shift(1)
    out["dropoffs_lag_2"] = drop.shift(2)
    # Cap at 180 min: a handful of zone-hours average >1 day (bad trip records).
    minutes = (df["arrival_avg_duration_seconds"] / 60.0).clip(upper=180).groupby(zone, sort=False).shift(1)
    out["duration_min_lag_1"] = minutes
    out["duration_min_roll_6"] = (minutes.groupby(zone, sort=False)
                                  .rolling(6, min_periods=1).mean().reset_index(level=0, drop=True))
    # Borough total at t-1 excluding the zone itself. min_count=1 keeps the total
    # missing (not 0) after the DST fall-back hour, whose counts are all missing.
    lag1 = df.groupby("zone_id", sort=False)[source].shift(1)
    borough_total = lag1.groupby([df["hour_utc"], df["borough"]]).transform("sum", min_count=1)
    out["borough_others_lag_1"] = np.log1p((borough_total - lag1).clip(lower=0))
    # City-wide total at t-1 (captures system-wide shocks such as storms).
    out["city_lag_1"] = np.log1p(lag1.groupby(df["hour_utc"]).transform("sum", min_count=1))
    return pd.DataFrame(out).astype("float32")


def neighbor_features(df, source):
    """Mean pickups of adjacent zones at t-1, and over the last 3 and 24 hours."""
    wide = df.pivot(index="hour_utc", columns="zone_id", values=source).astype("float64")
    A = adjacency_matrix(list(wide.columns))
    nbr = pd.DataFrame(wide.to_numpy() @ A.T, index=wide.index, columns=wide.columns)
    past = nbr.shift(1)  # rows are consecutive UTC hours, so this is t-1
    out = {"nbr_lag_1": past,
           "nbr_roll_3": past.rolling(3, min_periods=2).mean(),
           "nbr_roll_24": past.rolling(24, min_periods=12).mean()}
    # wide.T is zone-major with sorted zones and hours, matching df's sort order.
    return pd.DataFrame({k: np.log1p(v.T.to_numpy().ravel()) for k, v in out.items()},
                        index=df.index).astype("float32")


def weather_features(hour_utc):
    """Central Park weather observed in the hour before the forecast hour."""
    w = pd.read_csv(WEATHER)
    w["hour_utc"] = pd.to_datetime(w["hour_utc"], utc=True)
    w = w.set_index("hour_utc").sort_index()
    precip = w["precipitation"]
    feats = pd.DataFrame(index=w.index)
    feats["temp_c"] = w["temperature_2m"]
    feats["temp_hot"] = (w["temperature_2m"] - 25).clip(lower=0)   # demand rises in heat
    feats["temp_cold"] = (5 - w["temperature_2m"]).clip(lower=0)   # ... and in cold
    feats["precip_log"] = np.log1p(precip)
    feats["precip_3h_log"] = np.log1p(precip.rolling(3, min_periods=1).sum())
    feats["is_precip"] = (precip >= 0.1).astype(float)
    feats["heavy_precip"] = (precip >= 2.5).astype(float)
    feats["snow_3h"] = (w["snowfall"].rolling(3, min_periods=1).sum() > 0).astype(float)
    feats["wind_kmh"] = w["wind_speed_10m"]
    feats["humidity"] = w["relative_humidity_2m"]
    # Shift the time index forward one hour: the row used for hour t is weather at t-1.
    feats.index = feats.index + pd.Timedelta(hours=1)
    out = feats.reindex(hour_utc.to_numpy()).set_axis(hour_utc.index)
    return out.add_prefix("wx_").astype("float32")


def build(df, target):
    source = TARGETS[target]
    parts = [df[["hour_utc", "zone_id", "borough"]],
             calendar_features(df["hour_utc"]),
             history_features(df, source, "y"),
             context_features(df, source),
             neighbor_features(df, source),
             weather_features(df["hour_utc"])]
    if target in OTHER_SERVICE:
        other = OTHER_SERVICE[target]
        other_cols = [f"other_lag_{k}" for k in (1, 24, 168)] + ["other_roll_24"]
        parts.append(history_features(df, other, "other")[other_cols])
    features = pd.concat(parts, axis=1)
    features["target"] = target
    features["actual"] = df[source].astype("float64")  # NaN on the repeated fall-back hour
    features["y"] = np.log1p(features["actual"]).astype("float32")
    features["feature_version"] = VERSION
    return features


def evaluation_rows(df):
    frames = []
    for target, source in TARGETS.items():
        frames.append(pd.DataFrame({"target": target, "hour_utc": df["hour_utc"], "zone_id": df["zone_id"],
                                    "actual": df[source].astype("float64"), "borough": df["borough"]}))
    return pd.concat(frames, ignore_index=True)


def main():
    df = load_hourly()
    evaluation_rows(df).to_parquet(PROCESSED / "evaluation_rows_v1.parquet", index=False)
    print("wrote evaluation_rows_v1.parquet")
    for target in TARGETS:
        features = build(df, target)
        path = PROCESSED / f"features_{VERSION}_{target}.parquet"
        features.to_parquet(path, index=False)
        print(f"wrote {path.name}: {features.shape}")


if __name__ == "__main__":
    main()
