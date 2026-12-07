"""Build versioned shared zone-hour feature datasets from hourly TLC data."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from src.data.aggregate_tlc import ARRIVAL_COUNT_COLUMNS, ARRIVAL_DURATION_COLUMNS, PICKUP_COUNT_COLUMNS
from src.features.features import calendar_base, demand_history, nearby_arrivals
from src.features.weather import previous_hour_weather, weather_coverage

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/tlc"
PROCESSED = ROOT / "data/processed"


def sql_path(path):
    return "'" + str(path).replace("'", "''") + "'"


def build(pilot=False):
    suffix = "_pilot" if pilot else ""
    hourly = PROCESSED / ("tlc_pickups_hourly_pilot.parquet" if pilot else "tlc_pickups_hourly_arrivals_v1.parquet")
    weather_path = RAW / "central_park_asos_202212_202412.csv"
    neighbors = ROOT / "data/zone_neighbors_v1.csv"
    weather = previous_hour_weather(weather_path)
    # DuckDB's hourly grid is UTC stored as timezone-naive timestamps.
    weather["hour_utc"] = weather["hour_utc"].dt.tz_localize(None)
    weather["weather_observed_utc"] = weather["weather_observed_utc"].dt.tz_localize(None)
    with TemporaryDirectory(dir=PROCESSED) as temp, duckdb.connect(config={"threads": 2}) as db:
        db.execute("SET temp_directory = ?", [str(Path(temp) / "spill")])
        db.execute(f"CREATE TEMP VIEW hourly_input AS SELECT * FROM read_parquet({sql_path(hourly)})")
        db.execute(f"""CREATE TEMP VIEW zone_lookup AS SELECT LocationID::INTEGER AS zone_id, Borough AS borough
                      FROM read_csv_auto({sql_path(RAW / 'taxi_zone_lookup.csv')}) WHERE Borough IN ('Bronx', 'Brooklyn', 'Manhattan', 'Queens', 'Staten Island')""")
        db.execute(f"CREATE TEMP VIEW neighbors AS SELECT * FROM read_csv_auto({sql_path(neighbors)})")
        db.register("weather_input", weather)
        calendar_base(db)
        demand_history(db)
        nearby_arrivals(db)
        raw = set(PICKUP_COUNT_COLUMNS + ARRIVAL_COUNT_COLUMNS + ARRIVAL_DURATION_COLUMNS)
        columns = [r[0] for r in db.execute("DESCRIBE all_features").fetchall() if r[0] not in raw]
        select = ", ".join(f'd."{name}"' for name in columns)
        shared = Path(temp) / "shared.parquet"
        query = f"""SELECT {select}, d.pickups_yellow AS target_yellow,
            d.pickups_fhvhv AS target_fhvhv, d.pickups AS target_combined,
            w.weather_observed_utc, w.temperature_c_lag1, w.precipitation_mm_lag1,
            'v1' AS feature_version
            FROM all_features d LEFT JOIN weather_input w USING (hour_utc)"""
        db.execute("COPY (" + query + ") TO ? (FORMAT PARQUET, COMPRESSION ZSTD)", [str(shared)])
        for target in ("yellow", "fhvhv", "combined"):
            output = PROCESSED / f"features_{target}_v1{suffix}.parquet"
            db.execute(f"COPY (SELECT * EXCLUDE (target_yellow, target_fhvhv, target_combined), "
                       f"target_{target} AS actual FROM read_parquet({sql_path(shared)})) TO "
                       f"{sql_path(output)} (FORMAT PARQUET, COMPRESSION ZSTD)")
            print(f"Wrote {output}", flush=True)
        hours = db.execute("SELECT DISTINCT hour_utc FROM hourly_input ORDER BY hour_utc").fetchnumpy()["hour_utc"]
        print(f"Weather missing hours: {weather_coverage(weather, hours)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    build(parser.parse_args().pilot)
