"""Leakage-aware reference forecasts."""
import numpy as np
import pandas as pd

from .data import KEYS, load_data, prediction_batch


def weekly_naive(rows, data=None):
    """Return counts from the same target and zone 168 elapsed hours earlier."""
    history = load_data(data)
    keys = rows[KEYS].copy()
    keys["hour_utc"] = pd.to_datetime(keys.hour_utc, utc=True) - pd.Timedelta(hours=168)
    return keys.merge(history[KEYS + ["actual"]], on=KEYS, how="left", sort=False, validate="many_to_one").actual.to_numpy()


def historical_mean(train, rows, fold):
    """Predict log counts using only supplied training rows' local hour of week."""
    train = load_data(train)
    rows = rows.copy()
    for table in (train, rows):
        local = pd.to_datetime(table.hour_utc, utc=True).dt.tz_convert("America/New_York")
        table["_hour_of_week"] = local.dt.day_of_week * 24 + local.dt.hour
    means = train.groupby(["target", "zone_id", "_hour_of_week"], as_index=False).actual.mean()
    values = rows[["target", "zone_id", "_hour_of_week"]].merge(means, on=["target", "zone_id", "_hour_of_week"], how="left", sort=False, validate="many_to_one").actual.to_numpy()
    if not np.isfinite(values).all():
        raise ValueError("No training historical mean for some target/zone/hour-of-week combinations")
    return prediction_batch(rows, np.log1p(values), fold)
