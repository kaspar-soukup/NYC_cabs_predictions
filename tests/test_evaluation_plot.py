import unittest
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from src.evaluate import plot_day, prediction_batch


class PlotTest(unittest.TestCase):
    def test_dst_missing_and_seed(self):
        hours = pd.date_range("2023-11-05 04:00Z", periods=25, freq="h")
        data = pd.DataFrame([(h, z, "x", float(z), "Q") for h in hours for z in range(1, 5)], columns=["hour_utc", "zone_id", "target", "actual", "borough"])
        data.loc[(data.hour_utc == hours[1]), "actual"] = np.nan
        eligible = data[data.actual.notna()]
        pred = prediction_batch(eligible, np.log1p(eligible.actual), "5")
        fig, axes = plot_day(pred, day="2023-11-05", target="x", fold="5", data=data, seed=7)
        fig2, axes2 = plot_day(pred, day="2023-11-05", target="x", fold="5", data=data, seed=7)
        self.assertEqual([a.get_title() for a in axes], [a.get_title() for a in axes2])
        self.assertEqual(len(axes[0].lines[0].get_ydata()), 25)
        self.assertTrue(np.isnan(axes[0].lines[0].get_ydata()[1]))
        self.assertTrue(np.isnan(axes[0].lines[2].get_ydata()).all())
        self.assertTrue(axes[0].get_shared_y_axes().joined(axes[0], axes[1]))
        fig3, axes3 = plot_day(pred, day="2023-11-05", target="x", fold="5", data=data, zones=[4, 2, 1])
        self.assertEqual([a.get_title() for a in axes3], ["Zone 4", "Zone 2", "Zone 1"])
        plt.close(fig)
        plt.close(fig2)
        plt.close(fig3)


if __name__ == "__main__":
    unittest.main()
