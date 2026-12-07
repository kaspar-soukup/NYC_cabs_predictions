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

The shareable hourly pickup table can be committed to Git. Other generated data, model artifacts, and figures are ignored.

## Prepare TLC trip data

From the repository root:

```sh
python -m pip install -r requirements.txt
python src/data/prepare_tlc.py extract --pilot
python src/data/prepare_tlc.py build-hourly --pilot
```

The pilot uses December 2023 for lag history and January 2024 for targets. DuckDB reads the selected columns directly from TLC and saves them to `data/interim/tlc_selected/`. Reruns reuse validated extracts.

For the project's full run, replace `--pilot` with `--skip-november-2022` on both commands. The study window is December 2022 through December 2024. The January 2025 files capture December events logged in the following month. Omit both flags to include November 2022 boundary files as well.

If TLC range reads fail, download the original files to `data/raw/tlc/` with a three-second pause between transfers and extract locally:

```sh
python src/data/download_tlc.py --include-boundaries --skip-november-2022 --delay 3
python src/data/prepare_tlc.py extract --skip-november-2022 --local
```

Use `--pilot` on both commands for the pilot fallback. The slim extracts store `trip_miles` from `trip_distance` for yellow and green taxis and `trip_miles` for high-volume FHV. Regular FHV has a null value. Existing slim files without mileage are refreshed on extraction.

Run `python src/data/prepare_tlc.py benchmark` to compare the two download methods for January 2024 high-volume FHV and verify one day of pickup counts.

### Shareable hourly pickup table

Run `python src/data/prepare_tlc.py build-hourly --skip-november-2022` after extraction to create `data/processed/tlc_pickups_hourly.parquet`. It combines the four TLC services and covers December 2022 through December 2024, based on New York dates. December 2022 provides history for the first forecast in January 2023.

| Columns | Meaning |
| --- | --- |
| `hour_utc`, `zone_id` | Unique row key. The timestamp is the start of the recorded hour in UTC |
| `hour_local` | The same hour in New York local time |
| `pickups` | Total recorded pickups in this zone and hour |
| `pickups_q1` through `pickups_q4` | Counts for minutes 00–14, 15–29, 30–44, and 45–59 of this same hour |
| `is_ambiguous_local_hour` | True for both occurrences of the fall-back hour, when the source timestamps cannot distinguish them |

Hours with no recorded pickups have zero counts. Both fall-back rows keep their place on the UTC grid and have null counts. The spring-forward hour has no local row. Review the build log for counts excluded at those transitions. For forecasting, use the quarter-hour counts from the preceding UTC hour.

### Additional outputs from `build`

- `data/interim/tlc_hourly*.parquet` holds service and license counts by New York clock hour and zone, including duration sums and valid duration counts. Fall-back counts are available as combined local buckets in these files.
- `data/interim/tlc_audit*.parquet` records per-file row and eligible event totals, including events outside the named month. Pickups and drop-offs enter their own buckets based on event timestamp.
- `data/processed/tlc_model_hourly*.parquet` holds one row per eligible NYC taxi zone and forecast hour. The target is `target_log1p_pickups` and `hour_utc` is the start of the hour being predicted. Use `hour_local` for calendar labels. The full output marks 2023 as `train_validation` and 2024 as `test`.

Event features use completed hours before the forecast hour. The windows use elapsed UTC hours across spring-forward. Both occurrences of the fall-back hour are missing on the UTC grid, and rows affected by missing targets or required lag features are filtered after computing features. The three-hour duration mean is nullable when zero valid trips completed. The model uses federal holidays, including observed dates, and taxi zones that touch or overlap as neighbors.

The four columns `pickups_prev_hour_q1` through `pickups_prev_hour_q4` count pickups in successive 15-minute intervals of the preceding elapsed hour, from oldest to newest. For a 10:00 forecast on a normal day, the four intervals start at 09:00, 09:15, 09:30, and 09:45. Their sum equals `pickups_lag_1h`.
