# NYC taxi demand forecasting

Project brief: `instructions/nyc_cars_project.pdf`.

The project uses a Cookiecutter Data Science-inspired layout:

- `data/raw/`: original downloaded data.
- `data/interim/`: intermediate data and aggregates.
- `data/processed/`: modeling-ready data.
- `notebooks/`: exploratory analysis.
- `src/data/`, `src/features/`, and `src/models/`: data preparation, feature engineering, and modeling code.
- `models/`: generated model artifacts.
- `reports/figures/`: generated figures; other reports can go in `reports/`.
- `tests/`: project checks.

The hourly trip table is available as a generated Parquet file. The full build with arrival-duration columns exceeds GitHub's 100 MiB limit for regular Git files and requires Git LFS to track on GitHub. Other generated data, model artifacts, and figures are ignored. [GitHub file size limits](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github#file-size-limits)

## Prepare TLC trip data

From the repository root:

```sh
python -m pip install -r requirements.txt
python src/data/download_tlc.py --pilot
python src/data/prepare_tlc.py extract --pilot
python src/data/prepare_tlc.py build-hourly --pilot
```

The pilot uses December 2023 for lag history and January 2024 for targets. The downloader saves complete monthly trip files, the taxi zone lookup, and the zone boundaries to `data/raw/tlc/`. DuckDB reads the downloaded files and saves the selected columns in `data/interim/tlc_selected/`. Reruns skip completed downloads and reuse validated local extracts.

For the full study window from December 2022 through December 2024, use:

```sh
python src/data/download_tlc.py --include-boundaries --skip-november-2022 --delay 3
python src/data/prepare_tlc.py extract --skip-november-2022
python src/data/prepare_tlc.py build-hourly --skip-november-2022
```

The January 2025 files capture December events logged in the following month. Drop `--skip-november-2022` from all three commands to include November 2022 as well. The download command's `--delay 3` flag pauses three seconds between transfers.

The analysis includes yellow and green taxis and high-volume for-hire vehicles (including Uber and Lyft). It excludes regular FHV trips from downloads, extracts, counts, and model features. Existing regular FHV files are left on disk but are not used.

Both aggregation paths exclude entire trips when drop-off precedes pickup, except for reversals within the repeated fall-back hour that could be explained by the clock change. Rows with missing timestamps retain their existing treatment.

The extracts store `trip_miles` from `trip_distance` for yellow and green taxis and `trip_miles` for high-volume FHV. Existing extracts without mileage are refreshed on extraction.

### Shareable hourly pickup and drop-off table

Run `python src/data/prepare_tlc.py build-hourly --skip-november-2022` after extraction to create `data/processed/tlc_pickups_hourly.parquet`. It covers December 2022 through December 2024, based on New York dates. December 2022 provides history for the first forecast in January 2023.

| Columns | Meaning |
| --- | --- |
| `hour_utc`, `zone_id` | Together identify one row. The timestamp is the start of the recorded hour in UTC |
| `hour_local` | The same hour in New York local time |
| `pickups` | Total recorded pickups across all four services |
| `dropoffs` | Total recorded drop-offs across the included services, counted by the zone and hour where the trip ended |
| `pickups_yellow`, `pickups_green`, `pickups_fhvhv` | Hourly counts for yellow taxi, green taxi, regular for-hire, and all high-volume for-hire |
| `pickups_fhvhv_uber`, `pickups_fhvhv_lyft`, `pickups_fhvhv_other` | High-volume for-hire counts for Uber (license `HV0003`), Lyft (`HV0005`), and all other or missing licenses. [TLC high-volume FHV data dictionary](https://www.nyc.gov/assets/tlc/downloads/pdf/data_dictionary_trip_records_hvfhs.pdf) |
| Suffixes `_q1` through `_q4` | Each hourly pickup count has matching 15-minute counts for minutes 00–14, 15–29, 30–44, and 45–59, such as `pickups_fhvhv_uber_q1` |
| `arrival_avg_duration_seconds` | Distance-weighted mean trip duration in seconds for rides ending in the zone during the hour, rounded to a whole second |
| `is_ambiguous_local_hour` | True for both occurrences of the fall-back hour, when the source timestamps cannot distinguish them |

Select the columns you need for each zone-hour. For example, use `pickups_fhvhv_uber` for Uber or `pickups_fhvhv` for all high-volume FHV. The high-volume subtotal already includes the three provider columns.

Zone-hours with no eligible recorded events have zero counts for those events. Both occurrences of the fall-back hour keep their place on the UTC grid and have null pickup and drop-off counts. The spring-forward hour has no local row. Review the build log for counts excluded at those transitions. For forecasting, use the quarter-hour pickup counts from the preceding UTC hour.

Arrival duration is calculated as `sum(trip miles × trip seconds) / sum(trip miles)` using rides with both measurements. The aggregation uses raw values, including zero and negative measurements. High-volume FHV uses reported trip seconds. Yellow and green taxis use elapsed time between pickup and drop-off, adjusting for daylight saving when both timestamps map to a unique UTC hour. The clock mapping covers 35 days before the output window to support rides that started just before it.

An interval with no measured pairs or zero total weight has a null duration. The duration field is also null in the repeated fall-back hours. For forecasting, use completed intervals from before the forecast hour.

### Additional outputs from `build`

- `data/interim/tlc_hourly*.parquet` holds service and license counts by New York clock hour and zone, including duration sums and valid duration counts. Fall-back counts are available as combined local buckets in these files.
- `data/interim/tlc_audit*.parquet` records per-file row and eligible event totals, including events outside the named month. Pickups and drop-offs enter their own buckets based on event timestamp. The `invalid_timestamp_order` column counts trips removed because drop-off precedes pickup, except possible fall-back clock-change reversals. Both events from those removed trips are excluded from aggregation; trips with missing timestamps retain their existing treatment.
- `data/processed/tlc_model_hourly*.parquet` holds one row per eligible NYC taxi zone and forecast hour. The target is `target_log1p_pickups` and `hour_utc` is the start of the hour being predicted. Use `hour_local` for calendar labels. The full output marks 2023 as `train_validation` and 2024 as `test`.

Event features use completed hours before the forecast hour. The windows use elapsed UTC hours across spring-forward. Both occurrences of the fall-back hour are missing on the UTC grid, and rows affected by missing targets or required lag features are filtered after computing features. The three-hour duration mean is nullable when zero valid trips completed. The model uses federal holidays, including observed dates, and taxi zones that touch or overlap as neighbors.

The four columns `pickups_prev_hour_q1` through `pickups_prev_hour_q4` count pickups in successive 15-minute intervals of the preceding elapsed hour, from oldest to newest. For a 10:00 forecast on a normal day, the four intervals start at 09:00, 09:15, 09:30, and 09:45. Their sum equals `pickups_lag_1h`.
