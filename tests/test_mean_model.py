import numpy as np
import pandas as pd

from src.models.mean.__main__ import cross_validate


def test_mean_cross_validation_uses_only_matching_training_rows():
    hours = pd.date_range("2022-12-01 12:00Z", "2023-11-30 12:00Z", freq="D")
    rows = pd.DataFrame({"hour_utc": hours, "zone_id": 1, "target": "pickups", "borough": "Test"})
    rows["actual"] = np.where(rows.hour_utc < pd.Timestamp("2023-07-01", tz="UTC"), 2.0, 10.0)
    predictions, tables = cross_validate(rows)
    july = predictions[predictions.fold == "1"]
    assert np.allclose(np.expm1(july.y_pred_log), 2.0)
    assert july.hour_utc.tolist() == rows[(rows.hour_utc >= pd.Timestamp("2023-07-01 04:00Z")) & (rows.hour_utc < pd.Timestamp("2023-08-01 04:00Z"))].hour_utc.tolist()
    assert set(predictions.fold) == {"1", "2", "3", "4", "5"}
    assert "pooled" in set(tables["scores"].fold)
    assert "weekly" in set(tables["scores"].model)
