import unittest

import pandas as pd

from src.evaluate import final_test_split, validation_splits


class SplitsTest(unittest.TestCase):
    def test_calendar_boundaries_and_positions(self):
        dates = pd.to_datetime(["2022-12-31 23:00", "2023-01-01", "2023-03-12 01:00", "2023-03-12 03:00", "2023-07-01", "2023-08-01", "2023-09-01", "2023-10-01", "2023-11-01", "2023-12-01", "2024-01-01", "2025-01-01"], format="mixed").tz_localize("America/New_York")
        hours = list(dates.tz_convert("UTC")) + list(pd.to_datetime(["2023-11-05 05:00Z", "2023-11-05 06:00Z"]))
        rows = pd.DataFrame({"hour_utc": [h for h in hours for _ in range(2)], "zone_id": [1, 2] * len(hours)}, index=range(100, 100 + 2 * len(hours)))
        splits = list(validation_splits(rows))
        for i, (fold, train, valid) in enumerate(splits):
            self.assertEqual(fold, str(i + 1))
            self.assertEqual(set(valid[:2]), {2 * (4 + i), 2 * (4 + i) + 1})
            self.assertTrue(all(p % 2 == 0 and p + 1 in train for p in train if p % 2 == 0))
        self.assertTrue({24, 25, 26, 27}.issubset(set(splits[4][2])))
        _, train, test = final_test_split(rows)
        self.assertIn(18, train)
        self.assertEqual(set(test), {20, 21})


if __name__ == "__main__":
    unittest.main()
