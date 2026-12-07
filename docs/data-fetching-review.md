# NYC taxi data fetching review

Reviewed December 6, 2026. Historical results below describe the earlier four-service build; current builds exclude regular FHV, so counts and row-level features differ.

The pipeline takes monthly NYC Taxi and Limousine Commission (TLC) trip records and turns them into hourly pickup and drop-off counts for 262 taxi zones. Each row in the shareable table represents one zone and hour, with pickup columns for yellow taxi, green taxi, regular for-hire vehicles (FHV), and high-volume FHV, including columns for Uber, Lyft, and Other. One drop-off column counts arrivals across all four services. The table also includes distance-weighted average trip durations for arrivals in each 15-minute interval. The saved model dataset uses the combined pickup count as the target for the next-hour forecast. Weather data and separate model datasets by service are the main gaps relative to the project brief.

## How the data moves

```mermaid
flowchart TD
    TLC["NYC TLC monthly trip files and zone reference files"] --> Raw["download_tlc.py: save complete files to data/raw/tlc"]
    Raw --> Extracts["extract: read local trip files and save eight columns with validation records"]
    Extracts --> Hourly["build-hourly: pickups, drop-offs, and 15-minute trip durations"]
    Extracts --> Model["build: model features and service-level counts"]
    Raw --> Lookup["Local taxi zone lookup"]
    Raw --> Shapes["Local taxi zone boundaries"]
    Lookup --> Hourly
    Lookup --> Model
    Shapes --> Model
```

1. **Download.** `download_tlc.py` uses `curl` to save each complete monthly trip file, the taxi zone lookup, and the zone boundaries to `data/raw/tlc/`. It skips finished files and can resume partial transfers.
2. **Standardize locally.** `prepare_tlc.py extract` reads the downloaded trip files with DuckDB. Each extract retains pickup and drop-off timestamps and zone IDs, the service, and the high-volume license, reported duration, and mileage where available. It verifies the schema and row count, then saves a JSON record with the source, timestamp, and null counts in `data/interim/tlc_selected/`. Reruns reuse extracts validated against the same local path and schema. This cache check can miss a revised file at the same path.
3. **Build the outputs.** `build-hourly` uses the local zone lookup and extracts to write `data/processed/tlc_pickups_hourly.parquet` with one row per zone-hour. Pickup counts by service and provider have four matching 15-minute columns, and `dropoffs` holds the total arrivals for the hour. `build` also uses the local zone boundaries for model features. It writes the model dataset, an input audit, zone neighbors, and separate pickup and drop-off counts by service and license. [Downloader](../src/data/download_tlc.py) · [Extraction and builds](../src/data/prepare_tlc.py)

## Which dates and trips are included?

| Run | Monthly trip files requested | Dates in the shareable table | Forecast target dates |
| --- | --- | --- | --- |
| Pilot (`--pilot`) | December 2023 and January 2024 (8 files) | December 2023 through January 2024 | January 2024 |
| Full run used for the current data (`--skip-november-2022`) | December 2022 through January 2025 (104 files) | December 2022 through December 2024 | 2023 for training and validation, 2024 for testing |
| Full preparation with no flags | November 2022 through January 2025 (108 files) | Same full date window | Same full date window |

The table describes the `prepare_tlc.py` commands. The downloader needs `--include-boundaries` to fetch January 2025 or November 2022 in a full run. Use matching month options when downloading, extracting, and building. The extra files can contribute events near the study dates. I verified that the January 2025 files contain **27 pickups in December 2024** in the included zones. The current run skipped November 2022, so its effect on the December 2022 history remains unmeasured. [Month selection](../src/data/download_tlc.py) · [Run commands](../README.md#prepare-tlc-trip-data)

- **What counts as a pickup.** Each source row with a pickup timestamp in the study window and a pickup zone in the five boroughs contributes one count. The timestamp decides the hour even if its month differs from the file name. Newark Airport, unknown and missing pickup zones, and timestamps outside the window are excluded. If duplicate trip records are present, each eligible row is counted.
- **What counts as a drop-off.** Each recorded arrival is assigned to its drop-off zone and time, independently of its pickup. For example, a ride that starts at 9:50 in one zone and ends at 10:10 in another contributes a drop-off to the destination zone's 10 a.m. row. The same study window and five-borough zone rules apply to the arrival.
- **How trip duration is calculated.** For each 15-minute interval, multiply each arriving trip's duration by its miles, sum the products, then divide by the total miles of those same rides. The four duration columns use raw values without outlier filtering. Trips need both a duration and mileage to contribute. Regular FHV lacks mileage. An interval with no measured pairs or zero total weight has a blank result, as do the repeated fall-back hours.
- **How to select a service.** Use columns like `pickups_yellow` for yellow taxis, `pickups_fhvhv_uber` for Uber, and `pickups_fhvhv` for all high-volume FHV. The high-volume total includes Uber, Lyft, and Other. Other includes missing and unmapped high-volume licenses. Use `pickups` for the total across all four services.
- **Zeros and daylight saving.** On an ordinary hour, zero means no eligible records for that count and zone. The table uses UTC to keep a continuous timeline and includes the New York time as a label. When 1 a.m. happens twice in the fall, both UTC hours stay in the shareable table with blank pickup and drop-off counts because the source clock times cannot distinguish them. The spring-forward local hour is skipped. The model table drops rows with missing targets or required history, so it has gaps around the fall clock change. [Counting and validation](../src/data/aggregate_tlc.py#L78)

## What the saved files confirm

| Check | Result |
| --- | --- |
| Raw files and extracts | All 104 raw files had a matching extract and validation record. Parquet row counts matched for each pair, totaling 636,627,261 source rows. |
| Shareable hourly table | 4,791,456 zone-hour rows, covering 262 zones and 18,288 UTC hours. |
| Pickup totals | 582,583,062 pickups in the shareable table. The pickup breakdown matches the previous hourly and 15-minute counts at every zone-hour. Across the two fall clock changes, 1,048 rows have blank counts. The Other group has zero pickups in the current data. |
| Drop-off totals | 578,700,905 drop-offs in the shareable table. The repeated fall hours account for 147,488 excluded drop-offs, and nonexistent spring hours account for another 8. |
| Weighted trip durations | 17,757,377 zone-quarter-hours have a calculated duration, stored to four decimal places in four columns. The original 45 columns match the version before the duration and speed changes. |
| Model table | 2,287,784 train/validation rows for 2023 and 2,294,072 test rows for 2024. In both splits, the previous hour's four quarter-hour features sum to the one-hour pickup lag. |

The local pilot used eight validated inputs and produced 389,856 zone-hour rows.

## Decisions to confirm

| Question | What the pipeline does today |
| --- | --- |
| Should the main target combine all four services? | The model table predicts `log(1 + pickups)` for the combined total. The project brief also asks for service-specific experiments. The shareable table provides separate pickup columns for those experiments. Model features by service or provider are a later step. |
| Do the features match what you want to forecast with? | The model has zone and borough, calendar features, prior pickup counts, recent trends, nearby-zone pickups, recent drop-offs, and average duration of trips completed in the previous three hours. Trip mileage is retained in the extracts. Weather, precipitation, and temperature are absent. |
| Is the evaluation calendar the one you want? | The full model table labels 2023 as one training/validation period and 2024 as test. The suggested rolling validation folds within 2023 are left to the modeling step. Event features use earlier hours in the historical data. A live forecast would need another source for recent trips because these inputs are monthly files. |
| Are the edge-case rules acceptable? | The current run omits the November 2022 files, fills ordinary empty zone-hours with zero, leaves repeated fall hours blank in the shareable table, and excludes affected rows from the model table when a required value is missing. |

[Project brief](../instructions/nyc_cars_project.pdf) · [Run commands](../README.md)
