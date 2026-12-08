import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluate import align_predictions, prediction_batch
from src.evaluate.data import DEFAULT_DATA


class DataTest(unittest.TestCase):
    def test_default_path_is_project_data(self):
        self.assertEqual(DEFAULT_DATA, Path(__file__).resolve().parents[1] / "data/processed/evaluation_rows_v1.parquet")

    def setUp(self):
        self.data = pd.DataFrame({"target": ["pickups"] * 3, "hour_utc": pd.to_datetime(["2023-07-01 04:00Z", "2023-07-01 05:00Z", "2023-08-01 04:00Z"]), "zone_id": [1, 1, 1], "actual": [2, 3, 4], "borough": ["Queens"] * 3})
        self.july = prediction_batch(self.data.iloc[:2], [1., 2.], "1")
        self.august = prediction_batch(self.data.iloc[2:], [3.], "2")

    def test_batches_and_alignment(self):
        result = align_predictions(pd.concat([self.july.iloc[::-1], self.august]), self.data)
        self.assertEqual(len(result), 3)
        self.assertEqual(result.actual.tolist(), [2, 3, 4])

    def test_rejects_invalid_coverage(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            align_predictions(pd.concat([self.july, self.july]), self.data)
        with self.assertRaisesRegex(ValueError, "missing 1"):
            align_predictions(self.july.iloc[:1], self.data)
        with self.assertRaisesRegex(ValueError, "wrong-fold"):
            align_predictions(self.august.assign(fold="1"), self.data)
        with self.assertRaisesRegex(ValueError, "unexpected 1"):
            align_predictions(pd.concat([self.july, self.july.iloc[:1].assign(zone_id=2)]), self.data)
        with self.assertRaisesRegex(ValueError, "finite"):
            align_predictions(self.july.assign(y_pred_log=np.nan), self.data)


if __name__ == "__main__":
    unittest.main()
