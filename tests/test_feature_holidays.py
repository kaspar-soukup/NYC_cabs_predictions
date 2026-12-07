import unittest
from datetime import date

from src.features.holidays import is_federal_holiday


class HolidayTest(unittest.TestCase):
    def test_actual_and_observed_dates(self):
        # OPM's 2022 schedule lists Dec 31, Jun 20, and Dec 26 as observed.
        for value in (date(2021, 12, 31), date(2022, 1, 1), date(2022, 6, 19),
                      date(2022, 6, 20), date(2022, 12, 25), date(2022, 12, 26),
                      date(2023, 1, 1), date(2023, 1, 2), date(2024, 7, 4)):
            self.assertTrue(is_federal_holiday(value), value)
        self.assertFalse(is_federal_holiday(date(2024, 7, 5)))


if __name__ == "__main__":
    unittest.main()
