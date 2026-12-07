import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.features.weather import previous_hour_weather, weather_coverage


class WeatherTest(unittest.TestCase):
    def test_previous_hour_only_and_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "weather.csv"
            path.write_text("station,valid,tmpc,p01i\nNYC,2024-01-01 09:51,5,0.10\n"
                            "NYC,2024-01-01 10:51,9,T\n")
            weather = previous_hour_weather(path).set_index("hour_utc")
            ten = weather.loc[pd.Timestamp("2024-01-01 10:00", tz="UTC")]
            self.assertEqual(ten.temperature_c_lag1, 5)
            self.assertAlmostEqual(ten.precipitation_mm_lag1, 2.54)
            self.assertTrue(pd.isna(weather.loc[pd.Timestamp("2024-01-01 11:00", tz="UTC"), "precipitation_mm_lag1"]))
            counts = weather_coverage(weather.reset_index(), pd.date_range("2024-01-01 10:00", periods=3, freq="h", tz="UTC"))
            self.assertEqual(counts["weather_observed_utc"], 1)
            self.assertEqual(counts["precipitation_mm_lag1"], 2)


if __name__ == "__main__":
    unittest.main()
