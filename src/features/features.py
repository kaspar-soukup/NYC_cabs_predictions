"""Cutoff-aware feature construction on the hourly TLC grid using DuckDB."""

from datetime import date

from src.features.holidays import is_federal_holiday


def calendar_base(db):
    """Create the common grid from hourly_input and zone_lookup views.

    UTC is the elapsed-time key; hour_local is only for calendar features.
    """
    holidays = [date(year, month, day) for year in (2021, 2022, 2023, 2024, 2025)
                for month in range(1, 13) for day in range(1, 32)
                if valid_date(year, month, day) and is_federal_holiday(date(year, month, day))]
    dates = ", ".join(f"DATE '{day}'" for day in holidays)
    db.execute(f"""
        CREATE OR REPLACE TEMP VIEW feature_base AS
        SELECT h.*, z.borough,
            hour(h.hour_local)::INTEGER AS local_hour,
            ((dayofweek(h.hour_local) + 6) % 7)::INTEGER AS local_weekday,
            month(h.hour_local)::INTEGER AS local_month,
            sin(2 * pi() * hour(h.hour_local) / 24) AS hour_sin,
            cos(2 * pi() * hour(h.hour_local) / 24) AS hour_cos,
            sin(2 * pi() * ((dayofweek(h.hour_local) + 6) % 7) / 7) AS weekday_sin,
            cos(2 * pi() * ((dayofweek(h.hour_local) + 6) % 7) / 7) AS weekday_cos,
            h.hour_local::DATE IN ({dates}) AS federal_holiday
        FROM hourly_input h JOIN zone_lookup z USING (zone_id)
    """)
    count, unique = db.execute("SELECT count(*), count(DISTINCT (hour_utc, zone_id)) FROM feature_base").fetchone()
    input_count = db.execute("SELECT count(*) FROM hourly_input").fetchone()[0]
    if count != unique or count != input_count:
        raise ValueError("Hourly grid has duplicate keys or zones missing from lookup")


def valid_date(year, month, day):
    try:
        date(year, month, day)
        return True
    except ValueError:
        return False


SERVICES = {"yellow": "pickups_yellow", "fhvhv": "pickups_fhvhv", "combined": "pickups"}


def demand_history(db):
    """Build only elapsed-hour historical activity; incomplete windows stay null."""
    expressions = []
    order = "PARTITION BY zone_id ORDER BY hour_utc"
    for service, source in SERVICES.items():
        for n in (1, 2, 3, 24, 168):
            expressions.append(f"CASE WHEN lag(hour_utc, {n}) OVER w = hour_utc - INTERVAL '{n} hours' "
                               f"THEN lag({source}, {n}) OVER w END AS {service}_pickup_lag{n}")
        for n in (3, 24):
            frame = f"{order} RANGE BETWEEN INTERVAL '{n} hours' PRECEDING AND INTERVAL '1 hour' PRECEDING"
            expressions.append(f"CASE WHEN count({source}) OVER ({frame}) = {n} "
                               f"THEN avg({source}) OVER ({frame}) END AS {service}_pickup_mean{n}")
        frame = f"{order} RANGE BETWEEN INTERVAL '4 hours' PRECEDING AND INTERVAL '2 hours' PRECEDING"
        expressions.append(f"CASE WHEN count({source}) OVER ({frame}) = 3 AND "
                           f"lag(hour_utc) OVER w = hour_utc - INTERVAL '1 hour' "
                           f"THEN lag({source}) OVER w - avg({source}) OVER ({frame}) END AS {service}_pickup_trend")
        for q in range(1, 5):
            expressions.append(f"CASE WHEN lag(hour_utc) OVER w = hour_utc - INTERVAL '1 hour' "
                               f"THEN lag({source}_q{q}) OVER w END AS {service}_q{q}_lag1")
    db.execute(f"CREATE OR REPLACE TEMP VIEW demand_lags AS SELECT *, {', '.join(expressions)} "
               f"FROM feature_base WINDOW w AS ({order})")
    changes = []
    for service in SERVICES:
        for q in (2, 3, 4):
            changes.append(f"{service}_q{q}_lag1 - {service}_q{q-1}_lag1 AS {service}_q{q}_minus_q{q-1}")
        changes.append(f"{service}_q4_lag1 - {service}_q1_lag1 AS {service}_q4_minus_q1")
    db.execute(f"CREATE OR REPLACE TEMP VIEW demand_features AS SELECT *, {', '.join(changes)} FROM demand_lags")


def nearby_arrivals(db):
    """Add completed local and neighboring service activity from prior hours."""
    arrival_sources = {"yellow": "dropoffs_yellow", "fhvhv": "dropoffs_fhvhv", "combined": "dropoffs"}
    values = {**{f"{s}_neighbor_pickups": c for s, c in SERVICES.items()},
              **{f"{s}_neighbor_dropoffs": c for s, c in arrival_sources.items()}}
    aggregates = [f"CASE WHEN count(b.{source}) = max(s.neighbor_count) THEN sum(b.{source}) END AS {name}"
                  for name, source in values.items()]
    db.execute(f"""CREATE OR REPLACE TEMP VIEW neighbor_hour AS
        SELECT e.zone_id, b.hour_utc, {', '.join(aggregates)}
        FROM neighbors e JOIN feature_base b ON e.neighbor_zone_id = b.zone_id
        JOIN (SELECT zone_id, count(*) AS neighbor_count FROM neighbors GROUP BY zone_id) s ON s.zone_id = e.zone_id
        GROUP BY e.zone_id, b.hour_utc""")
    selections = []
    for service, source in arrival_sources.items():
        for n in (1, 2):
            selections.append(f"n{n}.{service}_neighbor_dropoffs AS {service}_neighbor_dropoffs_lag{n}")
            selections.append(f"CASE WHEN lag(d.hour_utc, {n}) OVER w = d.hour_utc - INTERVAL '{n} hours' "
                              f"THEN lag(d.{source}, {n}) OVER w END AS {service}_dropoffs_lag{n}")
        selections.append(f"n1.{service}_neighbor_pickups AS {service}_neighbor_pickups_lag1")
        duration = "arrival_avg_duration_seconds" + ("" if service == "combined" else f"_{service}")
        selections.append(f"CASE WHEN lag(d.hour_utc) OVER w = d.hour_utc - INTERVAL '1 hour' "
                          f"THEN lag(d.{duration}) OVER w END AS {service}_arrival_duration_lag1")
    db.execute(f"""CREATE OR REPLACE TEMP VIEW all_features AS
        SELECT d.*, {', '.join(selections)} FROM demand_features d
        LEFT JOIN neighbor_hour n1 ON n1.zone_id = d.zone_id AND n1.hour_utc = d.hour_utc - INTERVAL '1 hour'
        LEFT JOIN neighbor_hour n2 ON n2.zone_id = d.zone_id AND n2.hour_utc = d.hour_utc - INTERVAL '2 hours'
        WINDOW w AS (PARTITION BY d.zone_id ORDER BY d.hour_utc)""")
