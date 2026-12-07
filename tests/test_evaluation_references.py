import unittest
import numpy as np
import pandas as pd
from src.evaluate import historical_mean, weekly_naive


class ReferencesTest(unittest.TestCase):
    def test_weekly_elapsed_and_training_mean(self):
        data = pd.DataFrame({"target": ["x"] * 3, "zone_id": [1] * 3, "hour_utc": pd.to_datetime(["2023-03-05 07:00Z", "2023-03-12 07:00Z", "2023-03-19 07:00Z"]), "actual": [2., 8., 100.], "borough": ["Q"] * 3})
        self.assertEqual(weekly_naive(data.iloc[1:2], data)[0], 2)
        # The latter two instants share local weekday/hour; the evaluation value
        # must not enter the supplied training mean.
        result = historical_mean(data.iloc[:2], data.iloc[2:], "1")
        self.assertAlmostEqual(np.expm1(result.y_pred_log.iloc[0]), 8)


if __name__ == "__main__":
    unittest.main()
