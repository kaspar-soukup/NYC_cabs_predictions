"""Build hourly taxi demand data directly from downloaded TLC files."""

import argparse
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from aggregate_tlc import (
    DURATION_HISTORY, hourly_pickup_query, load_zone_lookup, make_clock,
    validate_hourly_pickups,
)
from download_tlc import (
    OUTPUT_DIR as RAW, SERVICES, add_month_options, filename_for, months_for,
)


PROCESSED = RAW.parents[1] / "processed"
COLUMNS = {
    "yellow": ("tpep_pickup_datetime", "tpep_dropoff_datetime"),
    "green": ("lpep_pickup_datetime", "lpep_dropoff_datetime"),
    "fhvhv": ("pickup_datetime", "dropoff_datetime"),
}
DISTANCE_COLUMNS = {"yellow": "trip_distance", "green": "trip_distance", "fhvhv": "trip_miles"}


def sql_string(value):
    return "'" + str(value).replace("'", "''") + "'"


def copy_parquet(db, query, path, *, compression_level=None):
    level = "" if compression_level is None else f", COMPRESSION_LEVEL {compression_level}"
    return db.execute(
        f"COPY ({query}) TO {sql_string(path)} (FORMAT PARQUET, COMPRESSION ZSTD{level})"
    ).fetchone()[0]


def connect():
    return duckdb.connect(config={"threads": 2})


def projection(service, source):
    # DuckDB reads only the columns used by this query
    pickup, dropoff = COLUMNS[service]
    license_column, duration = (
        ("hvfhs_license_num", "trip_time") if service == "fhvhv" else ("NULL", "NULL")
    )
    distance = DISTANCE_COLUMNS[service]
    return f"""
        SELECT {pickup}::TIMESTAMP AS pickup_at, {dropoff}::TIMESTAMP AS dropoff_at,
               PULocationID::INTEGER AS pickup_zone, DOLocationID::INTEGER AS dropoff_zone,
               '{service}' AS service, {license_column}::VARCHAR AS license,
               {duration}::INTEGER AS reported_seconds, {distance}::DOUBLE AS trip_miles
        FROM read_parquet({sql_string(source)})
    """


def study_window(pilot):
    if pilot:
        return datetime(2023, 12, 1), datetime(2024, 2, 1)
    return datetime(2022, 12, 1), datetime(2025, 1, 1)


def build_hourly(months, pilot):
    inputs = [(service, RAW / filename_for(service, month)) for month in months for service in SERVICES]
    missing = [path.name for _, path in inputs if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} files in {RAW}, starting with {missing[0]}. "
            "Run src/data/download_tlc.py with matching month options "
            "and --include-boundaries for a full run."
        )
    start, end = study_window(pilot)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    suffix = "_pilot" if pilot else "_arrivals_v1"
    path = PROCESSED / f"tlc_pickups_hourly{suffix}.parquet"
    with TemporaryDirectory(dir=PROCESSED) as temporary, connect() as db:
        db.execute("SET temp_directory = ?", [str(Path(temporary) / "spill")])
        make_clock(db, start, end, history=DURATION_HISTORY)
        load_zone_lookup(db, RAW)
        trips = " UNION ALL ".join(projection(service, path) for service, path in inputs)
        db.execute(f"CREATE TEMP VIEW raw_trips AS {trips}")
        query = hourly_pickup_query(db, start, end)
        # Compress the wide table and validate before replacing the previous file.
        partial = Path(temporary) / path.name
        rows = copy_parquet(db, query, partial, compression_level=15)
        validate_hourly_pickups(db, partial, rows)
        partial.replace(path)
    print(f"Wrote {path.name}: {rows:,} rows from {len(inputs)} monthly files", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    hourly_parser = commands.add_parser("build-hourly", help="Build the hourly trip table")
    add_month_options(hourly_parser)
    args = parser.parse_args()
    build_hourly(months_for(args), args.pilot)


if __name__ == "__main__":
    main()
