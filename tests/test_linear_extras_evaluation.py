"""Check migrated extra analyses against their previous scoring behavior."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src import evaluate
from src.models import linear_extras


class FakePreprocessor:
    """Supply a tiny design matrix for the learning-curve scoring fixture."""

    def fit_transform(self, rows):
        return np.ones((len(rows), 1))

    def transform(self, rows):
        return np.ones((len(rows), 1))


class FakeModel:
    """Produce deterministic predictions without testing model fitting again."""

    def __init__(self, alpha):
        self.coef_ = np.ones(1)

    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.full(len(X), np.log1p(3.))


class LinearExtrasEvaluationTest(unittest.TestCase):
    def test_preserves_historical_and_learning_curve_scores(self):
        """Compare both saved reports with legacy scores on identical rows."""
        dates = pd.date_range("2022-12-01 12:00", "2024-12-31 12:00", freq="D", tz="America/New_York").tz_convert("UTC")
        data = pd.DataFrame({"hour_utc": dates, "target": "pickups", "zone_id": 1, "borough": "Q"})
        data["actual"] = (np.arange(len(data)) % 13 + 1).astype(float)
        data["y"] = np.log1p(data.actual)
        batches = [evaluate.historical_mean(data.iloc[tr], data.iloc[va], fold)
                   for fold, tr, va in evaluate.validation_splits(data)]
        old_cv = evaluate.score(pd.concat(batches, ignore_index=True), data=data)["scores"]
        old_pooled = linear_extras.pooled(old_cv)
        fold, tr, val = list(evaluate.validation_splits(data))[-1]
        prediction = np.full(len(val), np.log1p(3.))
        old_learning = linear_extras.pooled(evaluate.score(
            evaluate.prediction_batch(data.iloc[val], prediction, fold), data=data)["scores"], fold)
        recorded = []
        original_scorer = evaluate.score_prepared

        def record_score(*args, **kwargs):
            """Capture the full computed score, including unsaved learning-curve MASE."""
            result = original_scorer(*args, **kwargs)
            recorded.append(result)
            return result

        with tempfile.TemporaryDirectory() as directory, \
             patch.object(linear_extras, "OUT", Path(directory)), \
             patch.object(linear_extras, "eval_rows", return_value=data), \
             patch.object(linear_extras, "load", return_value=(data, [])), \
             patch.object(linear_extras, "preprocessor", return_value=FakePreprocessor()), \
             patch.object(linear_extras, "GramLasso", FakeModel), \
             patch.object(evaluate, "score_prepared", side_effect=record_score), \
             patch.object(linear_extras, "plot_learning"):
            linear_extras.historical_mean()
            linear_extras.learning_curve(months=(1,))
            historical = pd.read_csv(Path(directory) / "historical_mean_scores.csv").set_index("split").loc["cv"]
            learning = pd.read_csv(Path(directory) / "learning_curve.csv")
        for metric in ("rmse", "mae", "mase", "log_rmse"):
            self.assertAlmostEqual(historical[metric], old_pooled[metric])
            for score in recorded[-2:]:
                self.assertAlmostEqual(linear_extras.pooled(score["scores"], fold)[metric], old_learning[metric])
            if metric != "mase":
                np.testing.assert_allclose(learning[metric], old_learning[metric])
        # A one-month denominator differs, proving the full-fold reference is retained.
        local = data.hour_utc.dt.tz_convert("America/New_York").dt.tz_localize(None)
        short = data[(local >= pd.Timestamp("2023-10-01")) & (local < pd.Timestamp("2023-11-01"))]
        short_reference = evaluate.prepare_fold(short, data.iloc[val], fold, history=data)
        short_score = linear_extras.pooled(evaluate.score_prepared([short_reference], [prediction])["scores"], fold)
        self.assertNotAlmostEqual(short_score.mase, old_learning.mase)


if __name__ == "__main__":
    unittest.main()
