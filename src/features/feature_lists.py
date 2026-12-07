"""Predictor lists; metadata and actual target are deliberately excluded."""

COMMON_FEATURES = ["zone_id", "borough", "local_hour", "local_weekday", "local_month",
                   "hour_sin", "hour_cos", "weekday_sin", "weekday_cos", "federal_holiday",
                   "temperature_c_lag1", "precipitation_mm_lag1"]


def history_features(service):
    return ([f"{service}_pickup_lag{n}" for n in (1, 2, 3, 24, 168)]
            + [f"{service}_pickup_mean3", f"{service}_pickup_mean24", f"{service}_pickup_trend"]
            + [f"{service}_q{n}_lag1" for n in (1, 2, 3, 4)]
            + [f"{service}_q{n}_minus_q{n-1}" for n in (2, 3, 4)]
            + [f"{service}_q4_minus_q1", f"{service}_neighbor_pickups_lag1"]
            + [f"{service}_neighbor_dropoffs_lag{n}" for n in (1, 2)]
            + [f"{service}_dropoffs_lag{n}" for n in (1, 2)]
            + [f"{service}_arrival_duration_lag1"])


YELLOW_HISTORY = history_features("yellow")
RIDEHAIL_HISTORY = history_features("fhvhv")
COMBINED_FEATURES = history_features("combined")
