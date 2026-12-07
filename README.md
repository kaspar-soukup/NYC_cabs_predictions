# NYC taxi demand forecasting

Forecast next-hour pickups by NYC taxi zone using yellow taxi, green taxi, and high-volume for-hire trip records. See the [assignment brief](instructions/nyc_cars_project.pdf), [team plan](docs/project-plan.md), and [evaluation rules](AGENTS.md).

## Prepare TLC trip data

Run from the repository root:

```sh
python -m pip install -r requirements.txt
python src/data/download_tlc.py --include-boundaries --skip-november-2022 --delay 3
python src/data/prepare_tlc.py build-hourly --skip-november-2022
```

The downloader reuses files in `data/raw/tlc/`. The build reads those files directly and writes `data/processed/tlc_pickups_hourly.parquet`. The table spans December 2022 through December 2024 in New York time. December 2022 supplies lag history, and the January 2025 source files capture December trips recorded in the following month.

For a quick check, use `download_tlc.py --pilot` and `prepare_tlc.py build-hourly --pilot` to build `tlc_pickups_hourly_pilot.parquet` for December 2023 and January 2024.

## Hourly table

| Columns | Meaning |
| --- | --- |
| `hour_utc`, `zone_id` | Unique zone-hour key |
| `hour_local`, `is_ambiguous_local_hour` | New York clock time and fall-back flag |
| `pickups`, `pickups_yellow`, `pickups_green`, `pickups_fhvhv` | Combined and service-level pickups |
| `pickups_fhvhv_uber`, `pickups_fhvhv_lyft`, `pickups_fhvhv_other` | Provider breakdown of high-volume for-hire pickups |
| Suffixes `_q1` through `_q4` | Pickup counts in successive 15-minute intervals |
| `dropoffs`, `arrival_avg_duration_seconds` | Arrivals across the included services and their distance-weighted mean duration |

Empty zone-hours have zero counts. Both occurrences of the repeated fall-back hour remain on the UTC grid with missing counts and durations. Use UTC for elapsed-hour lags and build features from completed hours before each forecast cutoff. The team builds model features from this table as described in the project plan.
