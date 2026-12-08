import unittest
import numpy as np
import pandas as pd
from src.evaluate import prediction_batch, score


class ScoringTest(unittest.TestCase):
    def test_pooled_weights_rows(self):
        hours = pd.to_datetime(["2023-07-01 04:00Z", "2023-07-01 05:00Z", "2023-08-01 04:00Z", "2023-09-01 04:00Z", "2023-10-01 04:00Z", "2023-11-01 04:00Z"])
        data = pd.DataFrame({"target": "x", "zone_id": 1, "hour_utc": hours, "actual": 0., "borough": "Q"})
        batches = [prediction_batch(data.iloc[:2], np.log1p([2., 2.]), "1")]
        batches += [prediction_batch(data.iloc[i:i+1], [0.], str(i)) for i in range(2, 6)]
        scores = score(pd.concat(batches), data=data)["scores"]
        pooled = scores[(scores.fold == "pooled") & (scores.population == "all")].iloc[0]
        self.assertAlmostEqual(pooled.rmse, np.sqrt(8 / 6))

    def test_metrics_and_common_rows(self):
        data = pd.DataFrame({"target": ["x"] * 4, "zone_id": [1] * 4, "hour_utc": pd.to_datetime(["2023-06-17 04:00Z", "2023-06-24 04:00Z", "2023-07-01 04:00Z", "2023-07-01 05:00Z"]), "actual": [1., 3., 5., 7.], "borough": ["Q"] * 4})
        predictions = prediction_batch(data.iloc[2:], np.log1p([3., 3.]), "1")
        scores = score(predictions, data=data)["scores"]
        all_model = scores[(scores.population == "all") & (scores.model == "model")].iloc[0]
        self.assertAlmostEqual(all_model.rmse, np.sqrt(10))
        self.assertAlmostEqual(all_model.mae, 3)
        self.assertAlmostEqual(all_model.mase, 1.5)
        common = scores[scores.population == "common"]
        self.assertEqual(common.n.tolist(), [1, 1])
        self.assertEqual(common.excluded.tolist(), [1, 1])

    def test_zero_denominator(self):
        data = pd.DataFrame({"target": ["x"] * 3, "zone_id": [1] * 3, "hour_utc": pd.to_datetime(["2023-06-17 04:00Z", "2023-06-24 04:00Z", "2023-07-01 04:00Z"]), "actual": [1., 1., 2.], "borough": ["Q"] * 3})
        result = score(prediction_batch(data.iloc[2:], [0.], "1"), data=data)["scores"]
        self.assertTrue(result.mase.isna().all())

    def test_diagnostics_use_training_and_rank_zones(self):
        data = pd.DataFrame({"target": ["x"] * 6, "zone_id": [1, 2, 3, 1, 2, 3], "hour_utc": pd.to_datetime(["2023-06-01 04:00Z"] * 3 + ["2023-07-01 04:00Z"] * 3), "actual": [1., 2., 3., 2., 100., 4.], "borough": ["Q"] * 6})
        result = score(prediction_batch(data.iloc[3:], np.log1p([2., 98., 0.]), "1"), data=data)
        self.assertEqual(result["zone_best"].zone_id.tolist(), [1, 2, 3])
        self.assertEqual(result["zone_worst"].zone_id.tolist(), [3, 2, 1])
        self.assertIn("mean_actual", result["zone_best"].columns)
        self.assertEqual(result["busy"].set_index("busy").loc["busy", "n"], 2)
        self.assertEqual(result["demand"].set_index("demand").loc["high", "n"], 2)


if __name__ == "__main__":
    unittest.main()
