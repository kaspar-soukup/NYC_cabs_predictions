"""Extract TLC Parquet columns and build the hourly taxi demand dataset."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from functools import partial
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import duckdb

from aggregate_tlc import (
    aggregate, hourly_pickup_query, load_zone_lookup, load_zones, make_clock, model_query,
    validate_hourly_pickups,
)
from download_tlc import (
    BASE_URL, OUTPUT_DIR as RAW, SERVICES, add_month_options, fetch, filename_for, months_for,
)


DATA = RAW.parents[1]
INTERIM = DATA / "interim"
SELECTED = INTERIM / "tlc_selected"
PROCESSED = DATA / "processed"
MISC_URL = BASE_URL.replace("/trip-data", "/misc")
ZONE_FILES = ("taxi_zone_lookup.csv", "taxi_zones.zip")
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


def copy_parquet(db, query, path):
    return db.execute(
        f"COPY ({query}) TO {sql_string(path)} (FORMAT PARQUET, COMPRESSION ZSTD)"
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


def extract_file(job, *, local):
    month, service = job
    filename = filename_for(service, month)
    destination = SELECTED / filename
    receipt = destination.with_suffix(".json")
    # Reuse extracts validated against the current schema
    if (destination.is_file() and receipt.is_file()
            and json.loads(receipt.read_text()).get("extract_schema") == SCHEMA):
        print(f"Already validated: {filename}", flush=True)
        return

    url = f"{BASE_URL}/{filename}"
    source = RAW / filename if local else url
    print(f"Reading {source}", flush=True)
    with connect() as db, TemporaryDirectory(dir=SELECTED) as temporary:
        if not local:
            db.execute("LOAD httpfs")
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
            "source_url": url,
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


def extract(months, local):
    SELECTED.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)
    if not local:
        with connect() as db:
            db.execute("INSTALL httpfs")
    # Process two files at a time for both local and remote reads
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(partial(extract_file, local=local), product(months, SERVICES)))

    # Fetch the zone lookup and boundaries used by the hourly build
    for name in ZONE_FILES:
        path = RAW / name
        if not path.is_file():
            fetch(f"{MISC_URL}/{name}", path)


def benchmark():
    filename = filename_for("fhvhv", "2024-01")
    url = f"{BASE_URL}/{filename}"
    RAW.mkdir(parents=True, exist_ok=True)
    full = RAW / filename
    with connect() as db, TemporaryDirectory(dir=RAW) as temporary:
        db.execute("INSTALL httpfs; LOAD httpfs; CALL enable_logging('HTTP')")
        selected = Path(temporary) / "selected.parquet"
        start = perf_counter()
        rows = copy_parquet(db, projection("fhvhv", url), selected)
        elapsed = perf_counter() - start
        received = db.execute("""
            SELECT sum(try_cast(entry.value AS BIGINT))
            FROM duckdb_logs_parsed('HTTP'), unnest(map_entries(response.headers)) AS h(entry)
            WHERE request.type = 'GET' AND right(response.status::VARCHAR, 3) IN ('200', '206')
              AND lower(entry.key) = 'content-length'
        """).fetchone()[0]
        print(json.dumps({
            "method": "projected", "http_body_bytes": received, "seconds": round(elapsed, 2),
            "output_bytes": selected.stat().st_size, "rows": rows,
        }), flush=True)

        start = perf_counter()
        downloaded = Path(temporary) / filename
        fetch(url, downloaded)
        elapsed = perf_counter() - start
        size = downloaded.stat().st_size
        print(json.dumps({
            "method": "full", "http_body_bytes": size, "seconds": round(elapsed, 2),
            "output_bytes": size,
        }), flush=True)

        # Compare raw and projected pickup counts for one day
        queries = []
        for path, timestamp, zone in (
            (downloaded, "pickup_datetime", "PULocationID"),
            (selected, "pickup_at", "pickup_zone"),
        ):
            queries.append(db.execute(f"""
                SELECT date_trunc('hour', {timestamp}), {zone}, count(*)
                FROM read_parquet(?)
                WHERE {timestamp} >= TIMESTAMP '2024-01-10'
                  AND {timestamp} < TIMESTAMP '2024-01-11'
                GROUP BY ALL ORDER BY ALL
            """, [str(path)]).fetchall())
        if queries[0] != queries[1] or not queries[0]:
            raise ValueError("January 10 high-volume pickup counts differ")
        print(f"Verified {len(queries[0]):,} zone-hours and "
              f"{sum(row[2] for row in queries[0]):,} pickups", flush=True)
        if not full.exists():
            downloaded.replace(full)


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
        make_clock(db, start, end)
        load_zone_lookup(db, RAW)
        query = hourly_pickup_query(db, files, start, end)
        # Validate before replacing an existing shareable file
        partial = Path(temporary) / path.name
        rows = copy_parquet(db, query, partial)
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
        make_clock(db, start - timedelta(days=35), end)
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
    commands.add_parser("benchmark", help="Compare projected and full Jan 2024 HVFHV downloads")
    extract_parser = commands.add_parser("extract", help="Fetch and validate slim Parquet extracts")
    extract_parser.add_argument("--local", action="store_true", help="Read full files from data/raw/tlc")
    hourly_parser = commands.add_parser("build-hourly", help="Build the shareable hourly pickup table")
    build_parser = commands.add_parser("build", help="Aggregate extracts and generate model features")
    add_month_options(extract_parser)
    add_month_options(hourly_parser)
    add_month_options(build_parser)
    args = parser.parse_args()

    if args.command == "benchmark":
        benchmark()
    elif args.command == "extract":
        extract(months_for(args), args.local)
    elif args.command == "build-hourly":
        build_hourly(months_for(args), args.pilot)
    else:
        build(months_for(args), args.pilot)


if __name__ == "__main__":
    main()
