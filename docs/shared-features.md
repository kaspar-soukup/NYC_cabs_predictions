# Shared features v1

Each `features_{yellow,fhvhv,combined}_v1.parquet` contains one row per UTC zone-hour, including December 2022 history through December 2024. `actual` is the corresponding pickup count; combined includes yellow, green and high-volume services. `hour_utc`, `hour_local`, `zone_id`, `borough`, `feature_version`, `weather_observed_utc`, and `is_ambiguous_local_hour` identify rows or provenance; they are not targets. `actual` is not a predictor. Compute `log1p(actual)` in model code, never store it as a feature. Eligible scoring rows have nonmissing `actual`; use identical rows for compared models and preserve missing predictors for imputation fitted on training data only.

At target hour t, activity from completed hours before t is used. The project assumes completed trip records are immediately available; operational latency has not been verified. All lags below use elapsed UTC hours, including across daylight-saving changes. Fall-back hours whose source timestamps cannot be disambiguated stay null and propagate to dependent features.

| Feature | Definition and missingness |
| --- | --- |
| `zone_id`, `borough`, `local_hour`, `local_weekday`, `local_month` | Zone and New York local calendar; weekday Monday=0. |
| `hour_sin`, `hour_cos`, `weekday_sin`, `weekday_cos` | Sine and cosine of 2π times local hour/24 or weekday/7. |
| `federal_holiday` | Actual or observed nationwide federal holiday, including cross-year observations; [OPM schedule](https://www.opm.gov/policy-data-oversight/pay-leave/federal-holidays/). |
| `{service}_pickup_lag{1,2,3,24,168}` | Count at t minus the stated elapsed hours. |
| `{service}_pickup_mean{3,24}` | Mean of completed previous 3 or 24 hours; null unless the entire window is present. |
| `{service}_pickup_trend` | Count at t−1 minus mean of t−2, t−3 and t−4; null unless all four are present. |
| `{service}_q{1..4}_lag1` | Prior-hour quarter counts; Q1 is minute 0–14 and Q4 45–59. |
| `{service}_q{2,3,4}_minus_q{1,2,3}`, `{service}_q4_minus_q1` | Consecutive previous-hour quarter changes and Q4 minus Q1. |
| `{service}_neighbor_pickups_lag1` | Sum of adjacent zones' pickups at t−1. |
| `{service}_neighbor_dropoffs_lag{1,2}` | Sum of adjacent zones' completed drop-offs at t−1 or t−2. |
| `{service}_dropoffs_lag{1,2}` | Local service-attributed completed drop-offs at t−1 or t−2. |
| `{service}_arrival_duration_lag1` | Distance-weighted trip duration of arrivals at t−1, in seconds; null without usable duration and distance. |
| `temperature_c_lag1`, `precipitation_mm_lag1` | Latest Central Park ASOS routine report timestamped in the previous UTC hour. Precipitation is the rolling hour ending at the station report, not the clock hour; trace amounts stay null. Missing reports stay null. |

`service` is `yellow`, `fhvhv`, or `combined`. Neighbor polygons share positive-length boundaries, excluding self and point-only contact; no neighbors or any missing neighbor value yields null. The five isolated zones and regeneration command are in the README. Weather provenance, coverage and the user-approved assumption that these prior-hour reports are available at the cutoff, despite unverified latency, are in [the weather audit](weather-source-audit.md).

Import `COMMON_FEATURES`, `YELLOW_HISTORY`, `RIDEHAIL_HISTORY` and `COMBINED_FEATURES` from `src.features.feature_lists`. For example, compare `COMMON_FEATURES + YELLOW_HISTORY` against that list plus `RIDEHAIL_HISTORY` on the same rows. Combined activity is excluded from both restricted-service lists. Fit encoders, scalers and imputers separately within each training split.
