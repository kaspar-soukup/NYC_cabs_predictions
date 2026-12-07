"""Aggregate TLC trips on an hourly UTC grid."""

from datetime import timedelta, timezone
from zoneinfo import ZoneInfo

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
ARRIVAL_SERVICES = ("yellow", "green", "fhvhv")
ARRIVAL_COUNT_COLUMNS = ("dropoffs", *(f"dropoffs_{s}" for s in ARRIVAL_SERVICES))
ARRIVAL_DURATION_COLUMNS = ("arrival_avg_duration_seconds", *(f"arrival_avg_duration_seconds_{s}" for s in ARRIVAL_SERVICES))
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


# Keep reversals in the repeated fall-back hour: local timestamps cannot
# distinguish the two occurrences of that hour. Missing timestamps are kept.
INVALID_TIMESTAMP_ORDER = """
    coalesce(dropoff_at < pickup_at AND NOT (
        month(pickup_at) = 11 AND dayofweek(pickup_at) = 0
        AND day(pickup_at) <= 7 AND hour(pickup_at) = 1
        AND pickup_at::DATE = dropoff_at::DATE AND hour(dropoff_at) = 1
    ), false)
"""


def aggregate_arrivals(db, start, end):
    service_aggregates = ",\n               ".join(
        f"count(*) FILTER (WHERE service = '{s}') AS dropoffs_{s}, "
        f"round(sum(miles * seconds) FILTER (WHERE service = '{s}') / "
        f"nullif(sum(miles) FILTER (WHERE service = '{s}' AND seconds IS NOT NULL), 0)) "
        f"AS arrival_avg_duration_seconds_{s}"
        for s in ARRIVAL_SERVICES
    )
    db.execute(f"""
        CREATE TEMP TABLE local_dropoffs AS
        WITH arrivals AS (
            SELECT date_trunc('hour', t.dropoff_at) AS hour_local, z.zone_id,
                   t.trip_miles AS miles, t.service,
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
                   AS arrival_avg_duration_seconds,
               {service_aggregates}
        FROM arrivals GROUP BY hour_local, zone_id
    """, [start, end])


def hourly_pickup_query(db, start, end):
    db.execute(f"""
        CREATE TEMP VIEW trips AS
        SELECT * FROM raw_trips WHERE NOT ({INVALID_TIMESTAMP_ORDER})
    """)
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
    arrivals = ",\n               ".join(
        f"CASE WHEN NOT c.repeated THEN coalesce(d.{column}, 0) END AS {column}"
        for column in ARRIVAL_COUNT_COLUMNS
    )
    return f"""
        WITH zone_hour AS (
            SELECT hour_local, zone_id, {aggregates}
            FROM local_pickups
            GROUP BY hour_local, zone_id
        )
        SELECT c.hour_utc, c.hour_local, z.zone_id,
               c.repeated AS is_ambiguous_local_hour, {counts},
               {arrivals},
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
    nullable_counts = ", ".join((*PICKUP_COUNT_COLUMNS, *ARRIVAL_COUNT_COLUMNS, *ARRIVAL_DURATION_COLUMNS))
    arrival_check = "dropoffs IS DISTINCT FROM " + " + ".join(f"dropoffs_{s}" for s in ARRIVAL_SERVICES)
    pickups, dropoffs, invalid = db.execute(f"""
        SELECT coalesce(sum(pickups), 0), coalesce(sum(dropoffs), 0),
               count(*) FILTER (
                   WHERE CASE WHEN is_ambiguous_local_hour THEN
                       coalesce({nullable_counts}) IS NOT NULL
                   ELSE dropoffs IS NULL OR {arrival_check} OR {invalid_counts}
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
