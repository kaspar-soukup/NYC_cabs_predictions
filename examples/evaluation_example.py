"""Run from the repository root: python -m examples.evaluation_example."""
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

from src import evaluate


def main():
    """Fit a small model per split, score ordered predictions, and draw a day."""
    # Independent eligibility and actuals fixture, including lag history.
    hours = pd.date_range("2022-12-01 12:00Z", "2023-11-30 12:00Z", freq="D")
    rows = pd.DataFrame([(hour, zone) for hour in hours for zone in (1, 2, 3)], columns=["hour_utc", "zone_id"])
    rows["target"] = "pickups"
    rows["borough"] = "Example"
    rows["actual"] = rows.zone_id + rows.hour_utc.dt.day_of_week
    rows["feature"] = rows.zone_id.astype(float)

    batches, prepared, ordered = [], [], []
    for fold, train, validation in evaluate.validation_splits(rows):
        model = make_pipeline(SimpleImputer(), DummyRegressor())
        model.fit(rows.iloc[train][["feature"]], np.log1p(rows.iloc[train].actual))
        prediction_rows = rows.iloc[validation]
        values = model.predict(prediction_rows[["feature"]])
        # Keep model predictions in exactly the order selected by validation positions.
        prepared.append(evaluate.prepare_fold(rows.iloc[train], prediction_rows, fold, history=rows))
        ordered.append(values)
        batches.append(evaluate.prediction_batch(prediction_rows, values, fold))
    predictions = pd.concat(batches, ignore_index=True)
    tables = evaluate.score_prepared(prepared, ordered, mode="full")
    print(tables["scores"].to_string(index=False))
    figure, _ = evaluate.plot_day(predictions, day="2023-07-01", target="pickups", fold="1", zones=[1, 2, 3], data=rows)
    figure.savefig("/tmp/taxi-evaluation-example.png")
    print("Plot: /tmp/taxi-evaluation-example.png")
    return tables


if __name__ == "__main__":
    main()
