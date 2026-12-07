"""Extract columns from downloaded TLC files and build hourly taxi demand data."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from aggregate_tlc import (
    DURATION_HISTORY, aggregate, hourly_pickup_query, load_zone_lookup, load_zones, make_clock, model_query,
    validate_hourly_pickups,
)
from download_tlc import (
    BASE_URL, OUTPUT_DIR as RAW, SERVICES, add_month_options, filename_for, months_for,
)


DATA = RAW.parents[1]
INTERIM = DATA / "interim"
SELECTED = INTERIM / "tlc_selected"
PROCESSED = DATA / "processed"
COLUMNS = {
    "yellow": ("tpep_pickup_datetime", "tpep_dropoff_datetime"),
    "green": ("lpep_pickup_datetime", "lpep_dropoff_datetime"),
    "fhv": ("pickup_datetime", "dropOff_datetime"),
    "fhvhv": ("pickup_datetime", "dropoff_datetime"),
}
DISTANCE_COLUMNS = {"yellow": "trip_distance", "green": "trip_distance", "fhvhv": "trip_miles"}
SCHEMA = {
    "pickup_at": "TIMESTAMP",
    "dropoff_at": "TIMESTAMP",
    "pickup_zone": "INTEGER",
    "dropoff_zone": "INTEGER",
    "service": "VARCHAR",
    "license": "VARCHAR",
    "reported_seconds": "INTEGER",
    "trip_miles": "DOUBLE",
}


def sql_string(value):
    return "'" + str(value).replace("'", "''") + "'"


def copy_parquet(db, query, path, *, compression_level=None):
    level = "" if compression_level is None else f", COMPRESSION_LEVEL {compression_level}"
    return db.execute(
        f"COPY ({query}) TO {sql_string(path)} (FORMAT PARQUET, COMPRESSION ZSTD{level})"
    ).fetchone()[0]


def connect():
    return duckdb.connect(config={"threads": 2})


def parquet_schema(db, path):
    fields = db.execute("DESCRIBE SELECT * FROM read_parquet(?)", [str(path)]).fetchall()
    return dict(field[:2] for field in fields)


def projection(service, source):
    # DuckDB reads only the columns used by this query
    pickup, dropoff = COLUMNS[service]
    license_column, duration = (
        ("hvfhs_license_num", "trip_time") if service == "fhvhv" else ("NULL", "NULL")
    )
    distance = DISTANCE_COLUMNS.get(service, "NULL")
    return f"""
        SELECT {pickup}::TIMESTAMP AS pickup_at, {dropoff}::TIMESTAMP AS dropoff_at,
               PULocationID::INTEGER AS pickup_zone, DOLocationID::INTEGER AS dropoff_zone,
               '{service}' AS service, {license_column}::VARCHAR AS license,
               {duration}::INTEGER AS reported_seconds, {distance}::DOUBLE AS trip_miles
        FROM read_parquet({sql_string(source)})
    """


def extract_file(job):
    month, service = job
    filename = filename_for(service, month)
    source = RAW / filename
    destination = SELECTED / filename
    receipt = destination.with_suffix(".json")
    # Reuse validated extracts produced from the local download.
    if destination.is_file() and receipt.is_file():
        previous = json.loads(receipt.read_text())
        if (previous.get("status") == "validated" and previous.get("extract_schema") == SCHEMA
                and previous.get("read_from") == str(source)):
            print(f"Already validated: {filename}", flush=True)
            return

    print(f"Reading {source}", flush=True)
    with connect() as db, TemporaryDirectory(dir=SELECTED) as temporary:
        output = Path(temporary) / filename
        copy_parquet(db, projection(service, source), output)

        # Check the output schema and row count, and record missing values
        extract_schema = parquet_schema(db, output)
        expected = db.execute(
            "SELECT num_rows FROM parquet_file_metadata(?)", [str(source)]
        ).fetchone()[0]
        nullable = [name for name in SCHEMA if name != "service"]
        null_counts = ", ".join(f"count(*) FILTER (WHERE {name} IS NULL)" for name in nullable)
        rows, *missing = db.execute(
            f"SELECT count(*), {null_counts} FROM read_parquet(?)", [str(output)]
        ).fetchone()
        if not rows or rows != expected or extract_schema != SCHEMA:
            raise ValueError(f"Extract validation failed for {filename}")
        log = {
            "source_url": f"{BASE_URL}/{filename}",
            "read_from": str(source),
            "retrieved_at": datetime.now(timezone.utc).isoformat(),
            "source_schema": parquet_schema(db, source),
            "extract_schema": extract_schema,
            "rows": rows,
            "null_rows": dict(zip(nullable, missing)),
            "status": "validated",
        }
        partial_receipt = Path(temporary) / receipt.name
        partial_receipt.write_text(json.dumps(log, indent=2) + "\n")
        output.replace(destination)
        partial_receipt.replace(receipt)
    print(f"Validated {filename}: {rows:,} rows", flush=True)


def extract(months):
    jobs = list(product(months, SERVICES))
    filenames = [filename_for(service, month) for month, service in jobs]
    missing = [name for name in filenames if not (RAW / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Run src/data/download_tlc.py first with matching month options "
            f"and --include-boundaries for a full run. "
            f"Missing {len(missing)} files in {RAW}, starting with {missing[0]}."
        )
    SELECTED.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(extract_file, jobs))


def extract_paths(months):
    files = [SELECTED / filename_for(service, month) for month in months for service in SERVICES]
    missing = [path.name for path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Run extract first. Missing {len(missing)} files, starting with {missing[0]}")
    return files


def study_window(pilot):
    if pilot:
        return datetime(2023, 12, 1), datetime(2024, 1, 1), datetime(2024, 2, 1)
    return datetime(2022, 12, 1), datetime(2023, 1, 1), datetime(2025, 1, 1)


def build_hourly(months, pilot):
    files = extract_paths(months)
    start, _, end = study_window(pilot)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    suffix = "_pilot" if pilot else ""
    path = PROCESSED / f"tlc_pickups_hourly{suffix}.parquet"
    with TemporaryDirectory(dir=PROCESSED) as temporary, connect() as db:
        db.execute("SET temp_directory = ?", [str(Path(temporary) / "spill")])
        make_clock(db, start, end, history=DURATION_HISTORY)
        load_zone_lookup(db, RAW)
        query = hourly_pickup_query(db, files, start, end)
        # Compress the wide table and validate before replacing the previous file.
        partial = Path(temporary) / path.name
        rows = copy_parquet(db, query, partial, compression_level=15)
        validate_hourly_pickups(db, partial, rows)
        partial.replace(path)
    print(f"Wrote {path.name}: {rows:,} rows from {len(files)} monthly files", flush=True)


def build(months, pilot):
    files = extract_paths(months)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    start, model_start, end = study_window(pilot)
    suffix = "_pilot" if pilot else ""
    with connect() as db:
        db.execute("SET temp_directory = ?", [str(INTERIM / ".duckdb_tmp")])
        make_clock(db, start - DURATION_HISTORY, end)
        load_zones(db, RAW)
        aggregate(db, files, start, end)
        targets = [
            ("FROM audit", INTERIM / f"tlc_audit{suffix}.parquet"),
            ("FROM neighbors", INTERIM / "tlc_zone_neighbors.parquet"),
            ("""SELECT hour_local, zone_id, service, license, pickups, dropoffs,
                       duration_seconds, duration_trips
                FROM service_counts""", INTERIM / f"tlc_hourly{suffix}.parquet"),
            (model_query(db, start, model_start, end, pilot),
             PROCESSED / f"tlc_model_hourly{suffix}.parquet"),
        ]
        for query, path in targets:
            with TemporaryDirectory(dir=path.parent) as temporary:
                partial = Path(temporary) / path.name
                rows = copy_parquet(db, query, partial)
                partial.replace(path)
            print(f"Wrote {path.name}: {rows:,} rows", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    extract_parser = commands.add_parser("extract", help="Extract and validate columns from downloaded files")
    # Accept the former flag so existing local commands still work.
    extract_parser.add_argument("--local", dest=argparse.SUPPRESS, action="store_true", help=argparse.SUPPRESS)
    hourly_parser = commands.add_parser("build-hourly", help="Build the shareable hourly trip-count table")
    build_parser = commands.add_parser("build", help="Aggregate extracts and generate model features")
    add_month_options(extract_parser)
    add_month_options(hourly_parser)
    add_month_options(build_parser)
    args = parser.parse_args()

    if args.command == "extract":
        extract(months_for(args))
    elif args.command == "build-hourly":
        build_hourly(months_for(args), args.pilot)
    else:
        build(months_for(args), args.pilot)


if __name__ == "__main__":
    main()
