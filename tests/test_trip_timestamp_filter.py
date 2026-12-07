import sys
import unittest
from datetime import datetime
from pathlib import Path

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/data'))
from aggregate_tlc import aggregate_arrivals, hourly_pickup_query, make_clock


class TimestampFilterTest(unittest.TestCase):
    def test_service_arrivals_reconcile_and_missing_duration_stays_null(self):
        db = duckdb.connect()
        start, end = datetime(2024, 1, 1), datetime(2024, 1, 2)
        make_clock(db, start, end)
        db.execute("CREATE TEMP TABLE zones (zone_id INTEGER); INSERT INTO zones VALUES (1)")
        db.execute("""CREATE TEMP VIEW trips AS SELECT * FROM (VALUES
            (TIMESTAMP '2024-01-01 10:10:00', 1, 1.0, 'yellow', NULL::INTEGER, TIMESTAMP '2024-01-01 10:00:00'),
            (TIMESTAMP '2024-01-01 10:20:00', 1, 2.0, 'green', NULL::INTEGER, NULL::TIMESTAMP),
            (TIMESTAMP '2024-01-01 10:30:00', 1, 3.0, 'fhvhv', 120, TIMESTAMP '2024-01-01 10:00:00')
        ) AS t(dropoff_at, dropoff_zone, trip_miles, service, reported_seconds, pickup_at)""")
        aggregate_arrivals(db, start, end)
        self.assertEqual(db.execute("""SELECT dropoffs, dropoffs_yellow, dropoffs_green,
            dropoffs_fhvhv, arrival_avg_duration_seconds_yellow,
            arrival_avg_duration_seconds_green, arrival_avg_duration_seconds_fhvhv
            FROM local_dropoffs""").fetchone(), (3, 1, 1, 1, 600, None, 120))
        db.close()

    def test_hourly_duration_is_weighted_and_rounded(self):
        db = duckdb.connect()
        start, end = datetime(2024, 1, 1), datetime(2024, 1, 2)
        make_clock(db, start, end)
        db.execute("CREATE TEMP TABLE zones (zone_id INTEGER); INSERT INTO zones VALUES (1)")
        db.execute("""CREATE TEMP VIEW trips AS SELECT * FROM (VALUES
            (TIMESTAMP '2024-01-01 10:01:00', 1, 1.0, 'fhvhv', 60, TIMESTAMP '2024-01-01 10:00:00'),
            (TIMESTAMP '2024-01-01 10:32:01', 1, 3.0, 'fhvhv', 121, TIMESTAMP '2024-01-01 10:30:00')
        ) AS t(dropoff_at, dropoff_zone, trip_miles, service, reported_seconds, pickup_at)""")
        aggregate_arrivals(db, start, end)
        self.assertEqual(db.execute("SELECT arrival_avg_duration_seconds FROM local_dropoffs").fetchone()[0], 106)
        db.close()

    def test_hourly_build_excludes_only_unexplained_reversals(self):
        db = duckdb.connect()
        db.execute("""CREATE TEMP VIEW input_rows AS SELECT * FROM (VALUES
            (TIMESTAMP '2024-11-03 00:30:00', TIMESTAMP '2024-11-03 00:40:00'),
            (TIMESTAMP '2024-11-03 00:50:00', TIMESTAMP '2024-11-03 00:45:00'),
            (TIMESTAMP '2024-11-03 01:50:00', TIMESTAMP '2024-11-03 01:10:00'),
            (TIMESTAMP '2024-11-03 02:10:00', TIMESTAMP '2024-11-03 00:50:00'),
            (TIMESTAMP '2024-11-04 01:50:00', TIMESTAMP '2024-11-04 01:10:00'),
            (TIMESTAMP '2024-11-03 00:30:00', NULL),
            (NULL, TIMESTAMP '2024-11-03 00:40:00')
        ) AS t(pickup_at, dropoff_at)""")
        db.execute("""CREATE TEMP VIEW raw_trips AS SELECT *, 1 AS pickup_zone, 1 AS dropoff_zone,
            'yellow' AS service, NULL::VARCHAR AS license, NULL::INTEGER AS reported_seconds,
            1.0::DOUBLE AS trip_miles FROM input_rows""")
        start, end = datetime(2024, 11, 3), datetime(2024, 11, 5)
        make_clock(db, start, end)
        db.execute('CREATE TEMP TABLE zones (zone_id INTEGER); INSERT INTO zones VALUES (1)')
        query = hourly_pickup_query(db, start, end)
        self.assertEqual(db.execute('SELECT sum(pickups) FROM local_pickups').fetchone()[0], 3)
        self.assertEqual(db.execute('SELECT sum(dropoffs) FROM local_dropoffs').fetchone()[0], 3)
        self.assertEqual(db.execute("SELECT arrival_avg_duration_seconds FROM local_dropoffs WHERE hour_local = TIMESTAMP '2024-11-03 00:00:00'").fetchone()[0], 600)
        ambiguous = db.execute(f"SELECT dropoffs, dropoffs_yellow, dropoffs_green, dropoffs_fhvhv, arrival_avg_duration_seconds_yellow FROM ({query}) WHERE is_ambiguous_local_hour").fetchall()
        self.assertEqual(ambiguous, [(None, None, None, None, None)] * 2)
        db.close()


if __name__ == '__main__':
    unittest.main()
