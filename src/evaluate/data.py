"""Prediction batches and independently defined evaluation populations.

The provisional v1 dataset is a long table with target, hour_utc, zone_id,
actual and borough. Each row represents an eligible feature row; missing
actuals are retained for history but excluded from evaluation coverage.
"""
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_DATA = Path(__file__).resolve().parents[2] / "data/processed/evaluation_rows_v1.parquet"
KEYS = ["target", "hour_utc", "zone_id"]
FOLDS = {str(i): (f"2023-{i+6:02d}-01", f"2023-{i+7:02d}-01") for i in range(1, 6)}
FOLDS["test"] = ("2024-01-01", "2025-01-01")


def _normalize(frame, columns):
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    frame = frame.copy()
    frame["hour_utc"] = pd.to_datetime(frame["hour_utc"], utc=True, errors="coerce")
    if frame[KEYS].isna().any().any():
        raise ValueError("target, hour_utc and zone_id must be non-null and valid")
    return frame


def load_data(data=None):
    """Load v1 shared rows, or use an independent caller-supplied fixture."""
    if data is None:
        if not DEFAULT_DATA.exists():
            raise FileNotFoundError(f"Shared evaluation dataset not found: {DEFAULT_DATA}; provide data= with an independent eligible-row table")
        data = pd.read_parquet(DEFAULT_DATA)
    data = _normalize(data, KEYS + ["actual", "borough"])
    if data.duplicated(KEYS).any():
        raise ValueError("Shared data contains duplicate target/UTC hour/zone keys")
    actual = pd.to_numeric(data.actual, errors="coerce")
    if ((data.actual.notna() & actual.isna()) | (actual.notna() & (~np.isfinite(actual) | (actual < 0)))).any():
        raise ValueError("actual must contain nonnegative finite counts or missing values")
    data["actual"] = actual
    return data


def prediction_batch(rows, y_pred_log, fold, target=None):
    """Copy prediction input keys and label every prediction with one fold."""
    if not isinstance(fold, str) or fold not in FOLDS:
        raise ValueError("fold must be one of '1' through '5' or 'test'")
    rows = rows.copy()
    if target is not None:
        rows["target"] = target
    result = _normalize(rows, KEYS)[KEYS].reset_index(drop=True)
    values = np.asarray(y_pred_log, dtype=float)
    if values.ndim != 1 or len(values) != len(result) or not np.isfinite(values).all():
        raise ValueError("y_pred_log must contain one finite value per row")
    result["fold"] = fold
    result["y_pred_log"] = values
    return result[["target", "fold", "hour_utc", "zone_id", "y_pred_log"]]


def align_predictions(predictions, data=None):
    """Check complete coverage for each submitted target and fold, then align."""
    data = load_data(data)
    pred = _normalize(predictions, KEYS + ["fold", "y_pred_log"])
    if pred.empty or pred.fold.isna().any() or not pred.fold.map(lambda f: isinstance(f, str) and f in FOLDS).all():
        raise ValueError("fold must be one of '1' through '5' or 'test'")
    pred["y_pred_log"] = pd.to_numeric(pred.y_pred_log, errors="coerce")
    if not np.isfinite(pred.y_pred_log).all():
        raise ValueError("y_pred_log must be finite")
    if pred.duplicated(["fold"] + KEYS).any():
        raise ValueError("Duplicate prediction keys within a fold")
    aligned = []
    for (target, fold), batch in pred.groupby(["target", "fold"], sort=False):
        start, end = FOLDS[fold]
        local = batch.hour_utc.dt.tz_convert("America/New_York").dt.tz_localize(None)
        if not ((local >= pd.Timestamp(start)) & (local < pd.Timestamp(end))).all():
            raise ValueError(f"Predictions for target {target!r}, fold {fold} have wrong-fold dates")
        local_data = data.hour_utc.dt.tz_convert("America/New_York").dt.tz_localize(None)
        expected = data[(data.target == target) & data.actual.notna() & (local_data >= pd.Timestamp(start)) & (local_data < pd.Timestamp(end))]
        merged = expected.merge(batch, on=KEYS, how="outer", indicator=True, validate="one_to_one")
        counts = merged._merge.value_counts()
        if (merged._merge != "both").any():
            raise ValueError(f"Coverage error for target {target!r}, fold {fold}: missing {counts.get('left_only', 0)}, unexpected {counts.get('right_only', 0)} prediction rows")
        aligned.append(merged.drop(columns="_merge"))
    return pd.concat(aligned, ignore_index=True)
