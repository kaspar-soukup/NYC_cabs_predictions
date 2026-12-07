"""Count and log scores for aligned forecasts."""
import numpy as np
import pandas as pd

from .data import FOLDS, align_predictions, load_data
from .references import weekly_naive


def _train(data, target, fold):
    local = data.hour_utc.dt.tz_convert("America/New_York").dt.tz_localize(None)
    return data[(data.target == target) & (local >= pd.Timestamp("2023-01-01")) & (local < pd.Timestamp(FOLDS[fold][0]))]


def _denominator(train):
    lag = weekly_naive(train, train)
    errors = np.abs(train.actual.to_numpy() - lag)
    errors = errors[np.isfinite(errors)]
    result = errors.mean() if len(errors) else np.nan
    return result if result > 0 else np.nan


def _metrics(group, column):
    actual = group.actual.to_numpy(dtype=float)
    forecast = group[column].to_numpy(dtype=float)
    error = forecast - actual
    log_forecast = group.y_pred_log.to_numpy(dtype=float) if column == "model" else np.log1p(forecast)
    log_error = log_forecast - np.log1p(actual)
    denom = group.denom.to_numpy(dtype=float)
    return {"n": len(group), "rmse": np.sqrt(np.mean(error ** 2)), "mae": np.mean(np.abs(error)),
            "log_rmse": np.sqrt(np.mean(log_error ** 2)), "log_mae": np.mean(np.abs(log_error)),
            "mase": np.mean(np.abs(error) / denom) if np.isfinite(denom).all() else np.nan,
            "mean_actual": np.mean(actual)}


def _diagnostics(rows, data):
    records = {name: [] for name in ["borough", "local_hour", "demand", "busy", "zone"]}
    summaries = []
    for (target, fold), group in rows.groupby(["target", "fold"], sort=True):
        group = group.copy()
        local = group.hour_utc.dt.tz_convert("America/New_York")
        group["local_hour"] = local.dt.hour
        training = _train(data, target, fold).actual.dropna()
        if len(training):
            low, high, busy = training.quantile([1/3, 2/3, .95])
            group["demand"] = np.where(group.actual <= low, "low", np.where(group.actual <= high, "medium", "high"))
            group["busy"] = np.where(group.actual >= busy, "busy", "typical")
        else:
            group["demand"] = "unavailable"
            group["busy"] = "unavailable"
        for name, column in [("borough", "borough"), ("local_hour", "local_hour"), ("demand", "demand"), ("busy", "busy"), ("zone", "zone_id")]:
            for value, part in group.groupby(column, dropna=False):
                records[name].append(dict(target=target, fold=fold, **{column: value}, **_metrics(part, "model")))
        zones = pd.DataFrame([r for r in records["zone"] if r["target"] == target and r["fold"] == fold]).sort_values(["rmse", "zone_id"])
        summaries.append(dict(target=target, fold=fold, zone_count=len(zones), median_rmse=zones.rmse.median(), min_rmse=zones.rmse.min(), max_rmse=zones.rmse.max()))
    result = {name: pd.DataFrame(value) for name, value in records.items()}
    result["zone_summary"] = pd.DataFrame(summaries)
    zones = result["zone"]
    result["zone_best"] = zones.sort_values(["rmse", "zone_id"]).groupby(["target", "fold"], sort=False).head(3).reset_index(drop=True)
    result["zone_worst"] = zones.sort_values(["rmse", "zone_id"], ascending=[False, True]).groupby(["target", "fold"], sort=False).head(3).reset_index(drop=True)
    return result


def score(predictions, *, data=None):
    """Return scores; benchmark comparisons explicitly use common valid rows."""
    data = load_data(data)
    rows = align_predictions(predictions, data)
    with np.errstate(over="ignore"):
        rows["model"] = np.maximum(np.expm1(rows.y_pred_log), 0)
    if not np.isfinite(rows.model).all():
        raise ValueError("y_pred_log produces non-finite count predictions")
    rows["weekly"] = weekly_naive(rows, data)
    rows["denom"] = np.nan
    for (target, fold), group in rows.groupby(["target", "fold"]):
        rows.loc[group.index, "denom"] = _denominator(_train(data, target, fold))
    results = []
    for (target, fold), group in rows.groupby(["target", "fold"], sort=True):
        for population, subset in [("all", group), ("common", group[group.weekly.notna()])]:
            if subset.empty:
                continue
            for model in (["model"] if population == "all" else ["model", "weekly"]):
                results.append(dict(target=target, fold=fold, population=population, model=model, excluded=len(group)-len(subset), **_metrics(subset, model)))
    for target, group in rows[rows.fold.isin([str(i) for i in range(1, 6)])].groupby("target"):
        if set(group.fold) != {str(i) for i in range(1, 6)}:
            continue
        for population, subset in [("all", group), ("common", group[group.weekly.notna()])]:
            if subset.empty:
                continue
            for model in (["model"] if population == "all" else ["model", "weekly"]):
                results.append(dict(target=target, fold="pooled", population=population, model=model, excluded=len(group)-len(subset), **_metrics(subset, model)))
    return {"scores": pd.DataFrame(results), "rows": rows, **_diagnostics(rows, data)}
