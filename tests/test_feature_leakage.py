"""Features for hour t must not change when activity at hour t or later changes."""
import numpy as np
import pandas as pd

from src.features.build_features import context_features, history_features


def _grid(hours=400, zones=(1, 2, 3), seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.MultiIndex.from_product([zones, pd.date_range("2023-01-01", periods=hours, freq="h", tz="UTC")],
                                     names=["zone_id", "hour_utc"])
    df = idx.to_frame(index=False)
    df["borough"] = "Manhattan"
    for col in ("pickups", "dropoffs"):
        df[col] = rng.poisson(50, len(df)).astype("float64")
    df["arrival_avg_duration_seconds"] = rng.uniform(300, 2400, len(df))
    return df


def _features(df):
    return pd.concat([history_features(df, "pickups", "y"), context_features(df, "pickups")], axis=1)


def test_lag_1_is_previous_hour_of_same_zone():
    df = _grid()
    feats = history_features(df, "pickups", "y")
    zone2 = df.zone_id == 2
    expected = np.log1p(df.loc[zone2, "pickups"]).shift(1)
    np.testing.assert_allclose(feats.loc[zone2, "y_lag_1"], expected, rtol=1e-6, equal_nan=True)


def test_features_ignore_current_and_future_hours():
    df = _grid()
    t = df.hour_utc.unique()[300]
    before = _features(df)
    changed = df.copy()
    future = changed.hour_utc >= t
    for col in ("pickups", "dropoffs", "arrival_avg_duration_seconds"):
        changed.loc[future, col] *= 7
    after = _features(changed)
    at_t = (df.hour_utc == t).to_numpy()
    pd.testing.assert_frame_equal(before[at_t], after[at_t])
