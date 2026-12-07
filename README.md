# NYC taxi demand forecasting

Forecast next-hour pickups by NYC taxi zone using yellow taxi, green taxi, and high-volume for-hire trip records. See the [assignment brief](instructions/nyc_cars_project.pdf), [team plan](docs/project-plan.md), and [evaluation rules](AGENTS.md).

## Prepare TLC trip data

Run from the repository root:

```sh
python -m pip install -r requirements.txt
python src/data/download_tlc.py --include-boundaries --skip-november-2022 --delay 3
python src/data/prepare_tlc.py build-hourly --skip-november-2022
```

The downloader reuses files in `data/raw/tlc/`. The build reads those files directly and writes `data/processed/tlc_pickups_hourly_arrivals_v1.parquet`, preserving the older aggregate. The table spans December 2022 through December 2024 in New York time. December 2022 supplies lag history, and the January 2025 source files capture December trips recorded in the following month.

For a quick check, use `download_tlc.py --pilot` and `prepare_tlc.py build-hourly --pilot` to build `tlc_pickups_hourly_pilot.parquet` for December 2023 and January 2024.

Download the Central Park weather input and build the pilot features from the repository root:

```sh
curl -fsSL 'https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?station=NYC&data=tmpc&data=p01i&year1=2022&month1=12&day1=1&year2=2025&month2=1&day2=2&tz=Etc%2FUTC&format=comma&latlon=yes&elev=yes&missing=M&trace=T&direct=no&report_type=3' -o data/raw/tlc/central_park_asos_202212_202412.csv
python -m src.features.build_features --pilot
```

For the full datasets, build the full arrivals aggregate with the command above, then run `python -m src.features.build_features`. See the [feature reference](docs/shared-features.md) for definitions, weather timing assumptions, missing data and predictor lists.

## Hourly table

| Columns | Meaning |
| --- | --- |
| `hour_utc`, `zone_id` | Unique zone-hour key |
| `hour_local`, `is_ambiguous_local_hour` | New York clock time and fall-back flag |
| `pickups`, `pickups_yellow`, `pickups_green`, `pickups_fhvhv` | Combined and service-level pickups |
| `pickups_fhvhv_uber`, `pickups_fhvhv_lyft`, `pickups_fhvhv_other` | Provider breakdown of high-volume for-hire pickups |
| Suffixes `_q1` through `_q4` | Pickup counts in successive 15-minute intervals |
| `dropoffs`, `arrival_avg_duration_seconds` | Arrivals across the included services and their distance-weighted mean duration |
| `dropoffs_yellow`, `dropoffs_green`, `dropoffs_fhvhv` | Completed drop-offs by service; these sum to `dropoffs` |
| `arrival_avg_duration_seconds_yellow`, `arrival_avg_duration_seconds_green`, `arrival_avg_duration_seconds_fhvhv` | Service-specific distance-weighted duration of trips arriving in the hour; null if no usable duration and distance are available |

Empty zone-hours have zero counts. Both occurrences of the repeated fall-back hour remain on the UTC grid with missing counts and durations. Use UTC for elapsed-hour lags and build features from completed hours before each forecast cutoff. The team builds model features from this table as described in the project plan.

The versioned [zone neighbor table](data/zone_neighbors_v1.csv) is regenerated with `python src/features/build_neighbors.py` from `data/raw/tlc/taxi_zones.zip`. It contains directed pairs of five-borough TLC zones whose polygon boundaries share positive length; point-only contact and self-edges are excluded. With the downloaded boundaries, zones 46, 103, 104, 105 and 202 have no neighbors. Neighbor features must remain missing when a zone has no neighbors or any required neighbor observation is missing.

The holiday flag includes both the actual date and the weekday observed for the eleven nationwide federal holidays; Saturday holidays are observed Friday and Sunday holidays Monday. It includes observations crossing year boundaries, and excludes Washington, DC-only Inauguration Day. Dates and observation rules follow [OPM's federal holiday schedules](https://www.opm.gov/policy-data-oversight/pay-leave/federal-holidays/).
