"""Demonstrate common-row service comparisons: python -m examples.evaluation_example."""
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

from src import evaluate


def main():
    hours = pd.date_range("2022-12-01 12:00Z", "2023-11-30 12:00Z", freq="D")
    rows = pd.DataFrame([(hour, zone) for hour in hours for zone in (1, 2, 3)], columns=["hour_utc", "zone_id"])
    rows["borough"] = "Example"
    rows["actual"] = rows.zone_id + rows.hour_utc.dt.day_of_week
    rows["feature_version"] = "v1"
    rows["yellow_history"] = rows.zone_id.astype(float)
    rows["fhvhv_history"] = rows.hour_utc.dt.day_of_week.astype(float)
    scores = []
    for fold, train, validation in evaluate.validation_splits(rows):
        train_rows = rows.iloc[train]
        test_rows = rows.iloc[validation].reset_index(drop=True)
        for name, columns in [("own", ["yellow_history"]), ("cross", ["yellow_history", "fhvhv_history"])]:
            model = make_pipeline(SimpleImputer(), DummyRegressor())
            model.fit(train_rows[columns], np.log1p(train_rows.actual))
            prediction = test_rows[["hour_utc", "zone_id"]].copy()
            prediction["y_pred_log"] = model.predict(test_rows[columns])
            report = evaluate.score(prediction, test_rows, target="yellow", fold=fold, history=rows)
            result = report["scores"].query("population == 'all' and model == 'model'").iloc[0]
            scores.append({"experiment": name, "fold": fold, "n": result.n, "rmse": result.rmse})
    result = pd.DataFrame(scores)
    for name, group in result.groupby("experiment"):
        pooled = np.sqrt(np.sum(group.n * group.rmse ** 2) / group.n.sum())
        print(f"{name}: pooled count RMSE {pooled:.3f}")
    return result


if __name__ == "__main__":
    main()
