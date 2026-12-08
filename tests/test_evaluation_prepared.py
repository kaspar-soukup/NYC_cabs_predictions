"""Checks for fold references that can be reused by candidate models."""
import unittest

import numpy as np
import pandas as pd

from src import evaluate


class PreparedFoldTest(unittest.TestCase):
    def test_reuse_and_legacy_equivalence(self):
        """Repeated candidate scores share references and match checked scoring."""
        rows = pd.DataFrame({"target": "x", "zone_id": 1, "borough": "Q",
            "hour_utc": pd.to_datetime(["2023-06-17 04:00Z", "2023-06-24 04:00Z", "2023-07-01 04:00Z", "2023-07-01 05:00Z"]),
            "actual": [1., 3., 5., 7.]})
        train, validation = rows.iloc[:2], rows.iloc[2:]
        prepared = evaluate.prepare_fold(train, validation, "1", history=rows)
        for values in (np.log1p([3., 3.]), np.log1p([4., 5.])):
            actual = evaluate.score_prepared([prepared], [values], mode="full")
            legacy = evaluate.score(evaluate.prediction_batch(validation, values, "1"), data=rows)
            pd.testing.assert_frame_equal(actual["scores"], legacy["scores"])
            for name in ("borough", "local_hour", "demand", "busy", "zone"):
                pd.testing.assert_frame_equal(actual[name], legacy[name])
        self.assertEqual(prepared.denominator, 2.)

    def test_quick_pooled_and_prediction_errors(self):
        """Unequal fold sizes contribute individual rows to pooled RMSE."""
        dates = ["2023-07-01 04:00Z", "2023-07-01 05:00Z"] + [f"2023-{m:02d}-01 04:00Z" for m in range(8, 12)]
        rows = pd.DataFrame({"target": "x", "zone_id": 1, "borough": "Q", "hour_utc": pd.to_datetime(dates), "actual": 0.})
        folds = [evaluate.prepare_fold(rows.iloc[:0], rows.iloc[:2], "1")]
        folds += [evaluate.prepare_fold(rows.iloc[:0], rows.iloc[i:i+1], str(i)) for i in range(2, 6)]
        predictions = [np.log1p([2., 2.])] + [np.zeros(1) for _ in range(4)]
        quick = evaluate.score_prepared(folds, predictions)
        pooled = quick["scores"].set_index("fold").loc["pooled"]
        self.assertAlmostEqual(pooled.rmse, np.sqrt(8 / 6))
        self.assertEqual(set(quick), {"scores"})
        self.assertTrue(np.isnan(pooled.mase))
        with self.assertRaisesRegex(ValueError, "one finite value"):
            evaluate.score_prepared(folds, [np.zeros(1)] * 5)
        with self.assertRaisesRegex(ValueError, "mode"):
            evaluate.score_prepared(folds, predictions, mode="unknown")
        with self.assertRaisesRegex(ValueError, "non-finite count"):
            evaluate.score_prepared(folds, [np.full(2, 1000.)] + predictions[1:])
        floored = evaluate.score_prepared([folds[0]], [np.full(2, -1.)])["scores"].iloc[0]
        self.assertEqual(floored.rmse, 0.)
        self.assertEqual(floored.log_rmse, 1.)

    def test_history_and_training_only_statistics(self):
        rows = pd.DataFrame({
            "target": "x", "zone_id": 1, "borough": "Q",
            "hour_utc": pd.to_datetime(["2022-12-25 05:00Z", "2023-01-01 05:00Z", "2023-01-08 05:00Z", "2023-07-01 04:00Z"]),
            "actual": [100., 2., 4., 999.],
        })
        # The December row is needed for the evaluation forecast, not the denominator.
        validation = rows.iloc[[1]]
        prepared = evaluate.prepare_fold(rows.iloc[1:3], validation, "1", history=rows.iloc[:1])
        self.assertEqual(prepared.rows.weekly.iloc[0], 100.)
        self.assertEqual(prepared.denominator, 2.)
        np.testing.assert_allclose(prepared.thresholds, [2 + 2 / 3, 2 + 4 / 3, 3.9])
        self.assertEqual(prepared.rows.actual.iloc[0], 2.)

    def test_missing_training_pairs_and_input_validation(self):
        rows = pd.DataFrame({"target": ["x"], "zone_id": [1], "borough": ["Q"],
                             "hour_utc": pd.to_datetime(["2023-07-01 04:00Z"]), "actual": [5.]})
        prepared = evaluate.prepare_fold(rows.iloc[:0], rows, "1")
        self.assertTrue(np.isnan(prepared.denominator))
        self.assertTrue(np.isnan(prepared.rows.weekly.iloc[0]))
        self.assertTrue(all(np.isnan(v) for v in prepared.thresholds))
        with self.assertRaisesRegex(ValueError, "fold"):
            evaluate.prepare_fold(rows, rows, "invalid")


if __name__ == "__main__":
    unittest.main()
