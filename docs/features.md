# Shared features, version v1

Use `data/processed/features_v1_<target>.parquet` for every model. There is one file per target: `pickups` (yellow + green + high-volume FHV), `pickups_yellow` and `pickups_fhvhv`. Each file has one row per `(hour_utc, zone_id)` from December 2022 through December 2024: 262 zones × 18,288 hours.

## Build

```sh
pip install -r requirements.txt
# inputs: data/processed/tlc_pickups_hourly.parquet (README), data/processed/taxi_zone_lookup.csv,
#         taxi_zones/ shapefile at the repo root (TLC "taxi_zones.zip", unzipped)
python src/data/download_weather.py      # writes data/raw/weather/open_meteo_nyc_hourly.csv
python -m src.features.build_features    # ~2 min, ~1.7 GB RAM
```

The build also writes `data/processed/evaluation_rows_v1.parquet` for `src.evaluate`. It has `target`, `hour_utc`, `zone_id`, `actual` and `borough` for all three targets.

## Forecast cutoff

The forecast for hour t, written `[t, t+1)` in UTC, may use any trip activity completed before t, and nothing from t onward. In other words, a 10 a.m. forecast uses completed activity through 9:59 a.m.

- Every trip-based feature is computed from values shifted by at least one hour within the zone, before any rolling mean or difference.
- The hourly table is a complete zone × UTC-hour grid. A shift of k rows is therefore exactly k elapsed hours, including across daylight-saving changes.
- Weather comes from the row stamped t−1, so it uses observed conditions only, never forecasts.
- Calendar features are known in advance.
- `tests/test_feature_leakage.py` checks that features at t do not change when values at t or later change.

## Columns

Keys and labels are not features:

| Column | Meaning |
| --- | --- |
| `hour_utc`, `zone_id` | Row key (UTC hour start, TLC LocationID) |
| `target` | Target name, the same as the file suffix |
| `actual` | Pickups in hour t (the label). Missing on the repeated fall-back hour; drop those rows before training or scoring |
| `y` | `log1p(actual)`: the training target |
| `feature_version` | `"v1"` |

Features. "log" means `log1p` of a count.

| Column | Definition | Window and reason |
| --- | --- | --- |
| `borough` | Borough from `taxi_zone_lookup.csv` (string, categorical) | Fixed area effects |
| `hour`, `dow`, `hour_of_week`, `month` | New York local hour, day of week (Mon = 0), `dow*24 + hour`, month | Daily and weekly cycles. Linear models one-hot `hour_of_week`. Tree models can use `hour` and `dow` directly |
| `is_weekend`, `is_holiday`, `is_near_holiday` | Saturday/Sunday; US federal holiday; day before or after one | Holiday travel patterns |
| `y_lag_1`, `y_lag_2`, `y_lag_3` | log pickups at t−1, t−2, t−3 | "Recent" = last 3 hours: demand is strongly persistent hour to hour |
| `y_lag_24`, `y_lag_168` | log pickups at t−24, t−168 | Same hour yesterday and last week: daily and weekly seasonality |
| `y_roll_3`, `y_roll_6`, `y_roll_24`, `y_roll_168` | log of mean pickups over [t−w, t−1] | 3 h and 6 h capture short surges; 24 h removes the day–night cycle; 168 h gives a weekly baseline |
| `y_momentum` | `y_lag_1 − y_lag_2` | Direction of the latest change |
| `y_ratio_1_24` | `y_lag_1 − y_roll_24`, i.e. log of (lag₁ + 1) / (rolling 24 h + 1) | How unusual the last hour is against the past day |
| `dropoffs_lag_1`, `dropoffs_lag_2` | log drop-offs into the zone at t−1, t−2, all services combined | Recent arrivals generate return trips and bring idle drivers |
| `duration_min_lag_1`, `duration_min_roll_6` | Mean trip duration (minutes) of arrivals at t−1, and its 6 h mean; capped at 180 min | Congestion signal; 6 h smooths hours with few arrivals |
| `nbr_lag_1`, `nbr_roll_3`, `nbr_roll_24` | log mean pickups over adjacent zones at t−1, over 3 h, over 24 h | Demand spills over between neighbouring zones |
| `borough_others_lag_1`, `city_lag_1` | log total pickups at t−1 in the rest of the borough, and city-wide | Area-wide and city-wide shocks |
| `wx_temp_c`, `wx_temp_hot`, `wx_temp_cold` | Temperature (°C) at t−1, `max(temp − 25, 0)`, `max(5 − temp, 0)` | Heat and cold push people into cars; the hinges let linear models bend |
| `wx_precip_log`, `wx_precip_3h_log` | log precipitation (mm) in the hour before t−1, and its 3 h sum | Rain raises demand |
| `wx_is_precip`, `wx_heavy_precip` | Precipitation ≥ 0.1 mm, ≥ 2.5 mm in that hour | Threshold effects |
| `wx_snow_3h` | Any snowfall in the 3 h ending at t−1 | Snow days |
| `wx_wind_kmh`, `wx_humidity` | Wind speed (km/h), relative humidity (%) at t−1 | Weather discomfort |
| `other_lag_1`, `other_lag_24`, `other_lag_168`, `other_roll_24` | The other service's log pickups, computed like the `y_` columns. Yellow and FHVHV files only | Cross-service experiment |

In the yellow and FHVHV files, the `y_`, `nbr_`, `borough_others_` and `city_` columns are built from that service's own pickups.

## Definitions and sources

- **Adjacent zones** (`src/features/zone_neighbors.py`): zones whose polygons in the TLC `taxi_zones` shapefile lie within 200 ft of each other. Zones separated by water are not adjacent. The median zone has 5 neighbours. The six zones with no land neighbour (1, 46, 103, 104, 105, 202) use their 3 nearest zones by centroid distance instead.
- **Weather** (`src/data/download_weather.py`): Open-Meteo historical archive, hourly, at Central Park (40.7789, −73.9692), UTC timestamps, no missing hours. The archive is reanalysis-based (ERA5 plus local models), so it is close to, but not identical to, station observations.
  - **Known limitation (look-ahead):** reanalysis is computed after the fact. Its value for hour t−1 assimilates observations from a window around that hour, and the final product is published weeks later. It is therefore not exactly what a forecaster would have had at the cutoff. We use it as a proxy for observed t−1 weather. The effect on accuracy is negligible: weather coefficients in the linear models are about 0.005 on standardised features. A strictly point-in-time version would use NOAA hourly station reports for Central Park (ISD station 725053-94728) instead.
- **Holidays**: US federal holidays from pandas. NYC-specific days such as the Marathon are not flagged.

## Missing data and daylight saving

- **Fall-back hour.** The repeated local hour on the November fall-back date has missing counts in the base table, at 2 UTC hours per year. Its `actual` and `y` are missing. Lags and rolling means that land on it are missing too; rolling means use `min_periods` of half the window, so they rarely are. Borough and city totals for the following hour are also missing, not zero. Every feature has under 1% missing values. Impute inside each training fold: the linear models use the fold's training median, and trees can use native missing-value handling.
- **First rows.** The first 168 hours (early December 2022) have no `y_lag_168`. Training starts in January 2023, so this does not affect any split.
- **Trip duration.** It is missing when a zone has no arrivals in the hour (about 4% of zone-hours before the lag).
- **Spring-forward.** The skipped local hour simply does not exist on the UTC grid, so no handling is needed.

## Extrapolation warning for linear models

Under expanding-window validation, some conditions never occur in a fold's training months. For example, the Aug–Oct 2023 data has almost no hours below 5 °C, while November does. A linear model extrapolates such features without limit. `src/models/linear.py` therefore clips each numeric feature to its training-fold range before scaling. Tree models are not affected.

The linear models also leave out `y_momentum` and `y_ratio_1_24`. On the log scale they are exact differences of other lags, so they add no information to a linear model. Worse, after the DST fall-back hour, imputation breaks the identity, and the near-collinear directions blew up least-squares forecasts. Tree models can keep them.

## For the cross-service experiment

The hourly table only has drop-offs and trip durations combined across services. Following the project plan, `src/models/linear.py` leaves `dropoffs_*` and `duration_*` out for the yellow and FHVHV targets. Compare `--no-other-service` (drops `other_*`) with the full set.
