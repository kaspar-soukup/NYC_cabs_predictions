# Shared feature build v1: December 7, 2026

The full build used TLC yellow, green and high-volume monthly trip files from December 2022 through January 2025, listed and content-hashed in [tlc-input-sha256.txt](tlc-input-sha256.txt). January 2025 source files capture trips recorded after the December 2024 study period. The remaining inputs were:

| Input | SHA-256 |
| --- | --- |
| `taxi_zones.zip` | `f6d711917bb4340f8f644d5366c51665489eb2d426dd1a4a55677721ae5adf17` |
| `taxi_zone_lookup.csv` | `1a99e105092230f8620f301edcca7f80d3080642ff404d28ed957d3fa222c8ed` |
| `zone_neighbors_v1.csv` | `244594a6653027c13034972519d50fac1e97c238903fee42b78b06438f9e5ff7` |
| `central_park_asos_202212_202412.csv` | `bde1bbab7ff390088942b42d6662ed9524bede1d50087776fbcface04e43bc90` |

The full aggregate `data/processed/tlc_pickups_hourly_arrivals_v1.parquet` contains 4,791,456 rows. Validation reconciled 575,261,111 pickups and 550,759,050 drop-offs; ambiguous local hours and nonexistent local times are excluded from those totals. The three output datasets `data/processed/features_yellow_v1.parquet`, `features_fhvhv_v1.parquet`, and `features_combined_v1.parquet` each contain 4,791,456 unique zone-hour keys. Their targets reconcile to the hourly aggregate. Each contains 1,048 missing targets corresponding to the two occurrences of the two fall-back hours across 262 zones. The 2023 and 2024 periods have respectively 2,294,596 and 2,300,884 nonmissing rows per target.

Among the distinct study hours, 22 have no prior-hour weather report, 48 lack temperature, and 871 lack precipitation (including trace reports). The evaluator's automatic history lookup was exercised on 24 yellow rows from July 2023; it loaded `features_yellow_v1.parquet`, scored both model and weekly baseline, and produced a fold-specific MASE. The weather source, missingness and explicit availability assumption are documented in [weather-source-audit.md](weather-source-audit.md). Feature definitions and reproducible commands are in [shared-features.md](shared-features.md) and the [README](../README.md).
