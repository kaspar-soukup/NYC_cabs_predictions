import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/data'))
from aggregate_tlc import aggregate, aggregate_arrivals, hourly_pickup_query, make_clock


class TimestampFilterTest(unittest.TestCase):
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

    def test_both_aggregations_exclude_only_unexplained_reversals(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'yellow_tripdata_2024-11.parquet'
            db = duckdb.connect()
            db.execute("""COPY (SELECT * FROM (VALUES
                (TIMESTAMP '2024-11-03 00:30:00', TIMESTAMP '2024-11-03 00:40:00'),
                (TIMESTAMP '2024-11-03 00:50:00', TIMESTAMP '2024-11-03 00:45:00'),
                (TIMESTAMP '2024-11-03 01:50:00', TIMESTAMP '2024-11-03 01:10:00'),
                (TIMESTAMP '2024-11-03 02:10:00', TIMESTAMP '2024-11-03 00:50:00'),
                (TIMESTAMP '2024-11-04 01:50:00', TIMESTAMP '2024-11-04 01:10:00'),
                (TIMESTAMP '2024-11-03 00:30:00', NULL),
                (NULL, TIMESTAMP '2024-11-03 00:40:00')
            ) AS t(pickup_at, dropoff_at)) TO ? (FORMAT PARQUET)""", [str(path)])
            db.read_parquet(str(path)).create_view("input_rows")
            db.execute("""CREATE TEMP VIEW base AS SELECT *, 1 AS pickup_zone, 1 AS dropoff_zone,
                'yellow' AS service, NULL::VARCHAR AS license, NULL::INTEGER AS reported_seconds,
                1.0::DOUBLE AS trip_miles FROM input_rows""")
            db.execute('COPY base TO ? (FORMAT PARQUET)', [str(path.with_name('selected_2024-11.parquet'))])
            selected = path.with_name('selected_2024-11.parquet')
            start, end = datetime(2024, 11, 3), datetime(2024, 11, 5)
            make_clock(db, start, end)
            db.execute('CREATE TEMP TABLE zones (zone_id INTEGER); INSERT INTO zones VALUES (1)')
            hourly_pickup_query(db, [selected], start, end)
            self.assertEqual(db.execute('SELECT sum(pickups) FROM local_pickups').fetchone()[0], 3)
            self.assertEqual(db.execute('SELECT sum(dropoffs) FROM local_dropoffs').fetchone()[0], 3)
            self.assertEqual(db.execute("SELECT arrival_avg_duration_seconds FROM local_dropoffs WHERE hour_local = TIMESTAMP '2024-11-03 00:00:00'").fetchone()[0], 600)
            db.execute('DROP VIEW trips; DROP VIEW raw_trips')
            aggregate(db, [selected], start, end)
            self.assertEqual(db.execute('SELECT source_rows, invalid_timestamp_order, pickups, dropoffs FROM audit').fetchone(), (7, 3, 3, 3))
            db.close()


if __name__ == '__main__':
    unittest.main()
