"""Exercise linear-model scoring and output files with a small shared fixture."""
import tempfile
import unittest
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from src import evaluate
from src.models import linear


class LinearEvaluationTest(unittest.TestCase):
    def test_cross_validation_and_final_outputs(self):
        """The saved predictions, scores, and plot agree on representative rows."""
        dates = list(pd.date_range("2023-01-01 05:00Z", "2023-11-02 05:00Z", freq="MS"))
        dates += list(pd.date_range("2024-03-14 04:00Z", periods=24, freq="h"))
        rows = pd.DataFrame([(h, z) for h in dates for z in (161, 132, 79)], columns=["hour_utc", "zone_id"])
        rows["target"] = "pickups"
        rows["borough"] = "Q"
        rows["hour_of_week"] = rows.hour_utc.dt.dayofweek * 24 + rows.hour_utc.dt.hour
        rows["month"] = rows.hour_utc.dt.month
        rows["actual"] = (rows.zone_id % 10 + rows.hour_utc.dt.hour + 1).astype(float)
        rows["y"] = np.log1p(rows.actual)
        args = SimpleNamespace(target="pickups", no_other_service=False, alphas=[0.1], alpha=None, plot_day="2024-03-14")
        with tempfile.TemporaryDirectory() as directory, patch.object(linear, "load", return_value=(rows, [])), patch.object(evaluate, "load_data", return_value=rows):
            out = Path(directory)
            linear.cross_validate(args, out)
            linear.final_test(args, out)
            self.assertTrue((out / "rmse_vs_alpha.png").exists())
            self.assertTrue((out / "test_day_linear.png").exists())
            predictions = pd.read_parquet(out / "test_predictions_linear.parquet")
            self.assertEqual(len(predictions), 72)
            report = json.loads((out / "test_metrics_linear.json").read_text())
            self.assertTrue({"scores", "borough", "local_hour", "demand", "busy", "zone", "zone_summary", "zone_best", "zone_worst"}.issubset(report))
            self.assertNotIn("rows", report)
            actual = pd.DataFrame(report["scores"])
            legacy = evaluate.score(predictions, data=rows)["scores"]
            np.testing.assert_allclose(actual.rmse, legacy.rmse)
            self.assertTrue((out / "cv_predictions" / "lasso_0.1.parquet").exists())


if __name__ == "__main__":
    unittest.main()
