"""Calendar-based positional splits, independent of row ordering."""

import numpy as np
import pandas as pd


def _local_hours(rows):
    hours = pd.to_datetime(rows["hour_utc"], utc=True, errors="raise")
    if hours.isna().any():
        raise ValueError("hour_utc must not contain missing timestamps")
    return hours.dt.tz_convert("America/New_York")


def _indices(local, start, end):
    # Compare local wall times to local midnight boundaries; this also handles DST.
    wall = local.dt.tz_localize(None)
    return np.flatnonzero(((wall >= pd.Timestamp(start)) & (wall < pd.Timestamp(end))).to_numpy())


def validation_splits(rows):
    """Yield (fold, train positions, validation positions) for 2023."""
    local = _local_hours(rows)
    for month in range(7, 12):
        start = f"2023-{month:02d}-01"
        end = f"2023-{month + 1:02d}-01"
        yield str(month - 6), _indices(local, "2023-01-01", start), _indices(local, start, end)


def final_test_split(rows):
    """Return (test, train positions, test positions) for 2023/2024."""
    local = _local_hours(rows)
    return "test", _indices(local, "2023-01-01", "2024-01-01"), _indices(local, "2024-01-01", "2025-01-01")
