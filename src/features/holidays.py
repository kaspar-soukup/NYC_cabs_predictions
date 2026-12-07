"""Nationwide federal holidays, including actual and observed dates."""

from datetime import date, timedelta
from functools import lru_cache


def nth_weekday(year, month, weekday, n):
    first = date(year, month, 1)
    return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))


@lru_cache(maxsize=None)
def holidays_for_year(year):
    fixed = [date(year, month, day) for month, day in
             ((1, 1), (6, 19), (7, 4), (11, 11), (12, 25))]
    observed = [day + timedelta(days=-1 if day.weekday() == 5 else 1 if day.weekday() == 6 else 0)
                for day in fixed]
    may_last = date(year, 5, 31)
    return set(fixed + observed + [
        nth_weekday(year, 1, 0, 3), nth_weekday(year, 2, 0, 3),
        may_last - timedelta(days=may_last.weekday()),
        nth_weekday(year, 9, 0, 1), nth_weekday(year, 10, 0, 2),
        nth_weekday(year, 11, 3, 4),
    ])


def is_federal_holiday(day):
    """Include adjacent-year observations, e.g. New Year's Day on Friday Dec 31."""
    return any(day in holidays_for_year(year) for year in (day.year - 1, day.year, day.year + 1))
