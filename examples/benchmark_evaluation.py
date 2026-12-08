"""Compare repeated legacy full reports with prepared quick tuning scores."""
import time

import numpy as np
import pandas as pd

from src import evaluate


def main():
    """Build an hourly fixture, time preparation and three candidate evaluations."""
    hours = pd.date_range("2022-12-01", "2023-12-01", freq="h", inclusive="left", tz="UTC")
    rows = pd.MultiIndex.from_product([hours, range(10)], names=["hour_utc", "zone_id"]).to_frame(index=False)
    rows["target"] = "pickups"
    rows["borough"] = "Example"
    rows["actual"] = (rows.zone_id + rows.hour_utc.dt.hour + rows.hour_utc.dt.dayofweek).astype(float)
    start = time.perf_counter()
    prepared, batches, arrays = [], [], []
    for fold, train, test in evaluate.validation_splits(rows):
        validation = rows.iloc[test]
        prepared.append(evaluate.prepare_fold(rows.iloc[train], validation, fold, history=rows))
        values = np.log1p(validation.actual.to_numpy() * .9)
        arrays.append(values)
        batches.append(evaluate.prediction_batch(validation, values, fold))
    setup = time.perf_counter() - start
    predictions = pd.concat(batches, ignore_index=True)
    start = time.perf_counter()
    for _ in range(3):
        legacy = evaluate.score(predictions, data=rows)
    old_time = time.perf_counter() - start
    start = time.perf_counter()
    for _ in range(3):
        quick = evaluate.score_prepared(prepared, arrays, mode="quick")
    new_time = time.perf_counter() - start
    old_rmse = legacy["scores"].query("fold == 'pooled' and population == 'all'").rmse.iloc[0]
    new_rmse = quick["scores"].query("fold == 'pooled' and population == 'all'").rmse.iloc[0]
    np.testing.assert_allclose(old_rmse, new_rmse)
    print(f"{len(rows):,} history rows; {len(predictions):,} validation rows; 10 zones; 3 candidates")
    print(f"Preparation and batch construction: {setup:.3f}s")
    print(f"Legacy full scoring: {old_time:.3f}s; prepared quick scoring: {new_time:.3f}s")
    print(f"Pooled RMSE: {new_rmse:.6f}")


if __name__ == "__main__":
    main()
