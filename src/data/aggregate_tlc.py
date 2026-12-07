"""Build service aggregates and leakage-safe hourly features from TLC extracts."""

from datetime import timedelta, timezone
from zoneinfo import ZoneInfo

import holidays

HOUR = timedelta(hours=1)
DURATION_HISTORY = timedelta(days=35)
NY = ZoneInfo("America/New_York")
PICKUP_QUARTERS = """
    count(*) FILTER (WHERE minute(event_at) < 15) AS pickups_q1,
    count(*) FILTER (WHERE minute(event_at) BETWEEN 15 AND 29) AS pickups_q2,
    count(*) FILTER (WHERE minute(event_at) BETWEEN 30 AND 44) AS pickups_q3,
    count(*) FILTER (WHERE minute(event_at) >= 45) AS pickups_q4
"""
PICKUP_PERIODS = ("", "_q1", "_q2", "_q3", "_q4")
HVFHV_GROUPS = ("fhvhv_uber", "fhvhv_lyft", "fhvhv_other")
PICKUP_GROUPS = ("yellow", "green", *HVFHV_GROUPS)
PICKUP_TOTAL_COLUMNS = ("pickups", "pickups_fhvhv", *(f"pickups_{group}" for group in PICKUP_GROUPS))
PICKUP_COUNT_COLUMNS = tuple(
    f"{column}{period}" for column in PICKUP_TOTAL_COLUMNS for period in PICKUP_PERIODS
)
ARRIVAL_DURATION_COLUMNS = ("arrival_avg_duration_seconds",)
ARRIVAL_DURATION_TYPE = "BIGINT"


def make_clock(db, start, end, *, history=timedelta(0)):
    """Make the UTC hours and the inverse mapping for unambiguous NY hours."""
    utc = (start - history).replace(tzinfo=NY).astimezone(timezone.utc)
    stop = end.replace(tzinfo=NY).astimezone(timezone.utc)
    utc_hours, local_hours, offsets = [], [], []
    while utc < stop:
        local = utc.astimezone(NY)
        utc_hours.append(utc.replace(tzinfo=None))
        local_hours.append(local.replace(tzinfo=None))
        offsets.append(int(local.utcoffset().total_seconds()))
        utc += HOUR
    db.execute("""
        CREATE TEMP TABLE clock AS
        SELECT *, count(*) OVER (PARTITION BY hour_local) > 1 AS repeated
        FROM (
            SELECT unnest(?::TIMESTAMP[]) AS hour_utc,
                   unnest(?::TIMESTAMP[]) AS hour_local,
                   unnest(?::INTEGER[]) AS offset_seconds
        )
    """, [utc_hours, local_hours, offsets])
    db.execute("""
        CREATE TEMP TABLE local_clock AS
        SELECT hour_local, offset_seconds FROM clock WHERE NOT repeated
    """)
    if history:
        db.execute("DELETE FROM clock WHERE hour_local < ?", [start])


def load_zone_lookup(db, raw):
    db.execute("""
        CREATE TEMP TABLE zones AS
        SELECT LocationID::INTEGER AS zone_id, Borough AS borough, Zone AS zone
        FROM read_csv_auto(?)
        WHERE Borough IN ('Bronx', 'Brooklyn', 'Manhattan', 'Queens', 'Staten Island')
    """, [str(raw / "taxi_zone_lookup.csv")])


def load_zones(db, raw):
    load_zone_lookup(db, raw)
    db.execute("INSTALL spatial; LOAD spatial")
    db.execute("""
        CREATE TEMP TABLE shapes AS
        SELECT LocationID::INTEGER AS zone_id, ST_Union_Agg(ST_MakeValid(geom)) AS geom
        FROM ST_Read(?)
        SEMI JOIN zones ON LocationID::INTEGER = zones.zone_id
        GROUP BY 1
    """, [f"/vsizip/{raw / 'taxi_zones.zip'}/taxi_zones/taxi_zones.shp"])
    db.execute("""
        CREATE TEMP TABLE neighbors AS
        SELECT a.zone_id, b.zone_id AS neighbor_id
        FROM shapes a JOIN shapes b ON ST_Intersects(a.geom, b.geom)
        WHERE a.zone_id <> b.zone_id
    """)


# Keep reversals in the repeated fall-back hour: local timestamps cannot
# distinguish the two occurrences of that hour. Missing timestamps are kept.
INVALID_TIMESTAMP_ORDER = """
    coalesce(dropoff_at < pickup_at AND NOT (
        month(pickup_at) = 11 AND dayofweek(pickup_at) = 0
        AND day(pickup_at) <= 7 AND hour(pickup_at) = 1
        AND pickup_at::DATE = dropoff_at::DATE AND hour(dropoff_at) = 1
    ), false)
"""


def load_valid_trips(db, files):
    db.read_parquet([str(path) for path in files]).create_view("raw_trips", replace=True)
    db.execute(f"CREATE OR REPLACE TEMP VIEW trips AS SELECT * FROM raw_trips WHERE NOT ({INVALID_TIMESTAMP_ORDER})")


def aggregate_arrivals(db, start, end):
    db.execute(f"""
        CREATE TEMP TABLE local_dropoffs AS
        WITH arrivals AS (
            SELECT date_trunc('hour', t.dropoff_at) AS hour_local, z.zone_id,
                   t.trip_miles AS miles,
                   CASE WHEN t.service = 'fhvhv' THEN t.reported_seconds
                        WHEN t.service IN ('yellow', 'green') THEN
                            epoch(t.dropoff_at - t.pickup_at) + p.offset_seconds - d.offset_seconds
                   END AS seconds
            FROM trips t
            JOIN zones z ON t.dropoff_zone = z.zone_id
            LEFT JOIN local_clock p ON p.hour_local =
                CASE WHEN t.service IN ('yellow', 'green') THEN date_trunc('hour', t.pickup_at) END
            LEFT JOIN local_clock d ON d.hour_local =
                CASE WHEN t.service IN ('yellow', 'green') THEN date_trunc('hour', t.dropoff_at) END
            WHERE t.dropoff_at >= ? AND t.dropoff_at < ?
        )
        SELECT hour_local, zone_id, count(*) AS dropoffs,
               round(sum(miles * seconds) / nullif(sum(miles) FILTER (WHERE seconds IS NOT NULL), 0))
                   AS arrival_avg_duration_seconds
        FROM arrivals GROUP BY hour_local, zone_id
    """, [start, end])


def hourly_pickup_query(db, files, start, end):
    load_valid_trips(db, files)
    db.execute(f"""
        CREATE TEMP TABLE local_pickups AS
        SELECT date_trunc('hour', event_at) AS hour_local, z.zone_id, pickup_group,
               count(*) AS pickups, {PICKUP_QUARTERS}
        FROM (
            SELECT pickup_at AS event_at, pickup_zone,
                   CASE WHEN service = 'fhvhv' THEN
                       CASE license
                           WHEN 'HV0003' THEN 'fhvhv_uber'
                           WHEN 'HV0005' THEN 'fhvhv_lyft'
                           ELSE 'fhvhv_other'
                       END
                   ELSE service END AS pickup_group
            FROM trips
            WHERE pickup_at >= ? AND pickup_at < ?
        ) p
        JOIN zones z ON p.pickup_zone = z.zone_id
        GROUP BY ALL
    """, [start, end])
    aggregate_arrivals(db, start, end)

    # Sum each group's counts into its own columns before joining the UTC grid.
    group_filters = {
        "pickups": "",
        "pickups_fhvhv": "FILTER (WHERE starts_with(pickup_group, 'fhvhv_'))",
        **{f"pickups_{group}": f"FILTER (WHERE pickup_group = '{group}')" for group in PICKUP_GROUPS},
    }
    aggregates = ",\n                   ".join(
        f"(sum(pickups{period}) {group_filters[column]})::BIGINT AS {column}{period}"
        for column in PICKUP_TOTAL_COLUMNS for period in PICKUP_PERIODS
    )
    counts = ",\n               ".join(
        f"CASE WHEN NOT c.repeated THEN coalesce(p.{column}, 0) END AS {column}"
        for column in PICKUP_COUNT_COLUMNS
    )
    durations = ",\n               ".join(
        f"CASE WHEN NOT c.repeated THEN d.{column}::{ARRIVAL_DURATION_TYPE} END AS {column}"
        for column in ARRIVAL_DURATION_COLUMNS
    )
    return f"""
        WITH zone_hour AS (
            SELECT hour_local, zone_id, {aggregates}
            FROM local_pickups
            GROUP BY hour_local, zone_id
        )
        SELECT c.hour_utc, c.hour_local, z.zone_id,
               c.repeated AS is_ambiguous_local_hour, {counts},
               CASE WHEN NOT c.repeated THEN coalesce(d.dropoffs, 0) END AS dropoffs,
               {durations}
        FROM clock c CROSS JOIN zones z
        LEFT JOIN zone_hour p USING (hour_local, zone_id)
        LEFT JOIN local_dropoffs d USING (hour_local, zone_id)
        ORDER BY z.zone_id, c.hour_utc
    """


def validate_hourly_pickups(db, path, rows):
    expected_rows = db.execute("""
        SELECT (SELECT count(*) FROM clock) * (SELECT count(*) FROM zones)
    """).fetchone()[0]
    expected_counts = {
        event: db.execute(f"""
            WITH local_hours AS (SELECT hour_local, count(*) AS occurrences FROM clock GROUP BY 1)
            SELECT coalesce(sum({event}) FILTER (WHERE occurrences = 1), 0),
                   coalesce(sum({event}) FILTER (WHERE occurrences = 2), 0),
                   coalesce(sum({event}) FILTER (WHERE occurrences IS NULL), 0)
            FROM local_{event} LEFT JOIN local_hours USING (hour_local)
        """).fetchone()
        for event in ("pickups", "dropoffs")
    }
    hourly_checks = [
        f"{column} IS NULL OR {column} IS DISTINCT FROM "
        + " + ".join(f"{column}{period}" for period in PICKUP_PERIODS[1:])
        for column in PICKUP_TOTAL_COLUMNS
    ]
    group_checks = [
        f"{column}{period} IS DISTINCT FROM "
        + " + ".join(f"pickups_{group}{period}" for group in groups)
        for column, groups in (("pickups", PICKUP_GROUPS), ("pickups_fhvhv", HVFHV_GROUPS))
        for period in PICKUP_PERIODS
    ]
    invalid_counts = " OR ".join([*hourly_checks, *group_checks])
    nullable_counts = ", ".join((*PICKUP_COUNT_COLUMNS, "dropoffs", *ARRIVAL_DURATION_COLUMNS))
    pickups, dropoffs, invalid = db.execute(f"""
        SELECT coalesce(sum(pickups), 0), coalesce(sum(dropoffs), 0),
               count(*) FILTER (
                   WHERE CASE WHEN is_ambiguous_local_hour THEN
                       coalesce({nullable_counts}) IS NOT NULL
                   ELSE dropoffs IS NULL OR {invalid_counts}
                   END
               )
        FROM read_parquet(?)
    """, [str(path)]).fetchone()
    if (rows != expected_rows or invalid or pickups != expected_counts["pickups"][0]
            or dropoffs != expected_counts["dropoffs"][0]):
        raise ValueError("Hourly grid or counts failed validation")
    for event, (expected, ambiguous, unmapped) in expected_counts.items():
        print(f"Reconciled {expected:,} {event}. Local timestamps excluded: "
              f"{ambiguous:,} repeated-hour and {unmapped:,} nonexistent-hour {event}", flush=True)


def aggregate(db, files, start, end):
    db.execute("""
        CREATE TEMP TABLE partials (
            hour_local TIMESTAMP, zone_id INTEGER, service VARCHAR, license VARCHAR,
            pickups BIGINT, dropoffs BIGINT, duration_seconds DOUBLE, duration_trips BIGINT,
            pickups_q1 BIGINT, pickups_q2 BIGINT, pickups_q3 BIGINT, pickups_q4 BIGINT
        );
        CREATE TEMP TABLE audit (
            filename VARCHAR, source_rows BIGINT, pickups BIGINT, dropoffs BIGINT,
            pickups_outside_file_month BIGINT, dropoffs_outside_file_month BIGINT,
            cross_month_trips BIGINT, invalid_timestamp_order BIGINT
        );
    """)
    window = f">= TIMESTAMP '{start}' AND event_at < TIMESTAMP '{end}'"
    for path in files:
        load_valid_trips(db, [path])
        month = path.stem.rsplit("_", 1)[-1] + "-01"
        db.execute(f"""
            INSERT INTO audit
            SELECT ?, (SELECT count(*) FROM raw_trips),
                   count(*) FILTER (WHERE pickup_zone IS NOT NULL AND pickup_at >= ? AND pickup_at < ?),
                   count(*) FILTER (WHERE dropoff_zone IS NOT NULL AND dropoff_at >= ? AND dropoff_at < ?),
                   count(*) FILTER (
                       WHERE pickup_zone IS NOT NULL AND pickup_at >= ? AND pickup_at < ?
                         AND date_trunc('month', pickup_at) <> ?::DATE
                   ),
                   count(*) FILTER (
                       WHERE dropoff_zone IS NOT NULL AND dropoff_at >= ? AND dropoff_at < ?
                         AND date_trunc('month', dropoff_at) <> ?::DATE
                   ),
                   count(*) FILTER (
                       WHERE date_trunc('month', pickup_at) <> date_trunc('month', dropoff_at)
                   ),
                   (SELECT count(*) FROM raw_trips WHERE {INVALID_TIMESTAMP_ORDER})
            FROM trips
        """, [path.name, start, end, start, end, start, end, month, start, end, month])
        db.execute(f"""
            INSERT INTO partials
            WITH pickups AS (
                SELECT pickup_at AS event_at, pickup_zone AS zone_id, service, license
                FROM trips
                WHERE event_at {window} AND zone_id IS NOT NULL
            ), dropoffs AS (
                SELECT dropoff_at AS event_at, dropoff_zone AS zone_id, service, license,
                       CASE WHEN service = 'fhvhv' THEN reported_seconds
                            ELSE epoch(dropoff_at - pickup_at) +
                                 p.offset_seconds - d.offset_seconds
                       END AS seconds
                FROM trips
                LEFT JOIN local_clock p ON p.hour_local = date_trunc('hour', pickup_at)
                LEFT JOIN local_clock d ON d.hour_local = date_trunc('hour', dropoff_at)
                WHERE event_at {window} AND zone_id IS NOT NULL
            )
            SELECT date_trunc('hour', event_at), zone_id, service, license,
                   count(*), 0, 0, 0, {PICKUP_QUARTERS}
            FROM pickups GROUP BY ALL
            UNION ALL
            SELECT date_trunc('hour', event_at), zone_id, service, license,
                   0, count(*), coalesce(sum(seconds) FILTER (WHERE seconds > 0), 0),
                   count(*) FILTER (WHERE seconds > 0), 0, 0, 0, 0
            FROM dropoffs GROUP BY ALL
        """)
    db.execute("""
        CREATE TEMP TABLE service_counts AS
        SELECT hour_local, zone_id, service, license, sum(pickups)::BIGINT AS pickups,
               sum(dropoffs)::BIGINT AS dropoffs, sum(duration_seconds) AS duration_seconds,
               sum(duration_trips)::BIGINT AS duration_trips,
               sum(pickups_q1)::BIGINT AS pickups_q1, sum(pickups_q2)::BIGINT AS pickups_q2,
               sum(pickups_q3)::BIGINT AS pickups_q3, sum(pickups_q4)::BIGINT AS pickups_q4
        FROM partials GROUP BY ALL;
        DROP TABLE partials;
    """)
    expected = db.execute("SELECT sum(pickups), sum(dropoffs) FROM audit").fetchone()
    actual = db.execute("SELECT sum(pickups), sum(dropoffs) FROM service_counts").fetchone()
    if actual != expected:
        raise ValueError(f"Pickup/drop-off totals differ: source {expected}, aggregate {actual}")
    print(f"Reconciled {actual[0]:,} pickups and {actual[1]:,} drop-offs", flush=True)

    db.execute("""
        CREATE TEMP TABLE hourly AS
        SELECT hour_local, zone_id,
               sum(pickups)::BIGINT AS pickups, sum(dropoffs)::BIGINT AS dropoffs,
               sum(duration_seconds) AS duration_seconds,
               sum(duration_trips)::BIGINT AS duration_trips,
               sum(pickups_q1)::BIGINT AS pickups_q1, sum(pickups_q2)::BIGINT AS pickups_q2,
               sum(pickups_q3)::BIGINT AS pickups_q3, sum(pickups_q4)::BIGINT AS pickups_q4
        FROM service_counts GROUP BY ALL
    """)


def model_query(db, start, model_start, end, pilot):
    holiday_dates = list(holidays.US(years=range(start.year, end.year + 1), observed=True))
    db.execute("CREATE TEMP TABLE holiday_dates AS SELECT unnest(?::DATE[]) AS day", [holiday_dates])
    # Each row is keyed by the hour being predicted. Every event feature ends
    # before that hour, whereas calendar features describe the predicted hour.
    return f"""
        WITH nearby AS (
            SELECT n.zone_id, h.hour_local, sum(h.pickups)::BIGINT AS pickups
            FROM neighbors n JOIN hourly h ON n.neighbor_id = h.zone_id
            GROUP BY ALL
        ), grid AS (
            SELECT c.hour_utc, c.hour_local, z.zone_id, z.borough,
                   CASE WHEN NOT c.repeated THEN coalesce(h.pickups, 0) END AS pickups,
                   CASE WHEN NOT c.repeated THEN coalesce(h.pickups_q1, 0) END AS pickups_q1,
                   CASE WHEN NOT c.repeated THEN coalesce(h.pickups_q2, 0) END AS pickups_q2,
                   CASE WHEN NOT c.repeated THEN coalesce(h.pickups_q3, 0) END AS pickups_q3,
                   CASE WHEN NOT c.repeated THEN coalesce(h.pickups_q4, 0) END AS pickups_q4,
                   CASE WHEN NOT c.repeated THEN coalesce(h.dropoffs, 0) END AS dropoffs,
                   CASE WHEN NOT c.repeated THEN coalesce(h.duration_seconds, 0) END AS duration_seconds,
                   CASE WHEN NOT c.repeated THEN coalesce(h.duration_trips, 0) END AS duration_trips,
                   CASE WHEN NOT c.repeated THEN coalesce(n.pickups, 0) END AS nearby_pickups
            FROM clock c CROSS JOIN zones z
            LEFT JOIN hourly h USING (hour_local, zone_id)
            LEFT JOIN nearby n USING (hour_local, zone_id)
            WHERE c.hour_local >= TIMESTAMP '{start}' AND c.hour_local < TIMESTAMP '{end}'
        ), features AS (
            SELECT hour_utc, hour_local, zone_id, borough, pickups,
                   ln(1.0 + pickups) AS target_log1p_pickups,
                   hour(hour_local) AS hour_of_day, isodow(hour_local) AS day_of_week,
                   month(hour_local) AS month, hd.day IS NOT NULL AS is_holiday,
                   lag(pickups, 1) OVER timeline AS pickups_lag_1h,
                   lag(pickups_q1) OVER timeline AS pickups_prev_hour_q1,
                   lag(pickups_q2) OVER timeline AS pickups_prev_hour_q2,
                   lag(pickups_q3) OVER timeline AS pickups_prev_hour_q3,
                   lag(pickups_q4) OVER timeline AS pickups_prev_hour_q4,
                   lag(pickups, 2) OVER timeline AS pickups_lag_2h,
                   lag(pickups, 3) OVER timeline AS pickups_lag_3h,
                   lag(pickups, 24) OVER timeline AS pickups_lag_24h,
                   lag(pickups, 168) OVER timeline AS pickups_lag_168h,
                   CASE WHEN count(pickups) OVER last_3h = 3
                        THEN avg(pickups) OVER last_3h END AS pickups_mean_3h,
                   CASE WHEN count(pickups) OVER last_24h = 24
                        THEN avg(pickups) OVER last_24h END AS pickups_mean_24h,
                   lag(pickups, 1) OVER timeline - lag(pickups, 2) OVER timeline AS pickups_change_1h,
                   lag(nearby_pickups) OVER timeline AS nearby_pickups_lag_1h,
                   lag(dropoffs) OVER timeline AS dropoffs_lag_1h,
                   sum(duration_trips) OVER last_3h AS duration_trips_3h,
                   sum(duration_seconds) OVER last_3h /
                       nullif(sum(duration_trips) OVER last_3h, 0) AS mean_duration_seconds_3h
            FROM grid LEFT JOIN holiday_dates hd ON hour_local::DATE = hd.day
            WINDOW timeline AS (PARTITION BY zone_id ORDER BY hour_utc),
                   last_3h AS (timeline ROWS BETWEEN 3 PRECEDING AND 1 PRECEDING),
                   last_24h AS (timeline ROWS BETWEEN 24 PRECEDING AND 1 PRECEDING)
        )
        SELECT *, CASE WHEN {str(pilot).upper()} THEN 'pilot'
                       WHEN year(hour_local) = 2024 THEN 'test'
                       ELSE 'train_validation' END AS split
        FROM features
        WHERE hour_local >= TIMESTAMP '{model_start}'
          AND pickups IS NOT NULL AND pickups_mean_3h IS NOT NULL
          AND pickups_mean_24h IS NOT NULL AND pickups_lag_24h IS NOT NULL
          AND pickups_lag_168h IS NOT NULL
        ORDER BY zone_id, hour_utc
    """
