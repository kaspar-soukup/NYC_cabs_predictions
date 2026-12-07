import unittest

import numpy as np
import pandas as pd

from src import evaluate


class FeatureRowsScoreTest(unittest.TestCase):
    def test_key_alignment_missing_actual_and_training_mase(self):
        hours = pd.to_datetime(["2023-01-01 05:00Z", "2023-01-08 05:00Z",
                                "2023-06-25 04:00Z", "2023-07-02 04:00Z",
                                "2023-07-02 05:00Z"], utc=True)
        history = pd.DataFrame({"hour_utc": hours, "zone_id": 1, "actual": [2, 4, 3, 5, np.nan],
                                "borough": "Manhattan", "feature_version": "v1"})
        rows = history.iloc[3:].copy().reset_index(drop=True)
        keyed = rows[["hour_utc", "zone_id"]].copy()
        keyed["y_pred_log"] = np.log1p([6, 2])
        result = evaluate.score(keyed, rows, target="yellow", fold="1", history=history)
        scored = result["scores"]
        model = scored[(scored.population == "all") & (scored.model == "model")].iloc[0]
        self.assertEqual(model.n, 1)
        self.assertAlmostEqual(model.rmse, 1)
        self.assertAlmostEqual(model.mase, .5)
        self.assertEqual(result["rows"].weekly.iloc[0], 3)
        with self.assertRaisesRegex(ValueError, "keys"):
            evaluate.score(keyed.iloc[::-1], rows, target="yellow", fold="1", history=history)
        with self.assertRaisesRegex(ValueError, "incompatible"):
            evaluate.score(keyed, rows.assign(feature_version="v2"), target="yellow", fold="1", history=history)


if __name__ == "__main__":
    unittest.main()
