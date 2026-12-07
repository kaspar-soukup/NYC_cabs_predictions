import unittest

import duckdb

from src.features.features import calendar_base, demand_history, nearby_arrivals


class CalendarTest(unittest.TestCase):
    def test_neighbors_and_arrivals_use_prior_hours(self):
        db = duckdb.connect()
        cols = ", ".join(f"CASE WHEN zone_id = 3 AND n = 1 THEN NULL ELSE zone_id * 10 + n END AS {name}{suffix}" for name in
                         ("pickups_yellow", "pickups_fhvhv", "pickups") for suffix in ("", "_q1", "_q2", "_q3", "_q4"))
        arrivals = ", ".join(f"zone_id * 10 + n AS {name}" for name in
                             ("dropoffs_yellow", "dropoffs_fhvhv", "dropoffs", "arrival_avg_duration_seconds_yellow", "arrival_avg_duration_seconds_fhvhv", "arrival_avg_duration_seconds"))
        db.execute(f"""CREATE TEMP VIEW feature_base AS SELECT zone_id,
            TIMESTAMP '2024-01-01 08:00:00' + n * INTERVAL '1 hour' AS hour_utc,
            {cols}, {arrivals} FROM range(1, 5) z(zone_id) CROSS JOIN range(3) t(n)""")
        db.execute("CREATE TEMP VIEW neighbors AS SELECT * FROM (VALUES (1,2),(1,3)) n(zone_id,neighbor_zone_id)")
        demand_history(db)
        nearby_arrivals(db)
        row = db.execute("""SELECT yellow_neighbor_pickups_lag1, yellow_neighbor_dropoffs_lag1,
             yellow_neighbor_dropoffs_lag2, yellow_dropoffs_lag1, yellow_arrival_duration_lag1
             FROM all_features WHERE zone_id=1 AND hour_utc=TIMESTAMP '2024-01-01 10:00:00'""").fetchone()
        self.assertEqual(row, (None, 52, 50, 11, 11))
        self.assertIsNone(db.execute("SELECT yellow_neighbor_pickups_lag1 FROM all_features WHERE zone_id=4 AND hour_utc=TIMESTAMP '2024-01-01 10:00:00'").fetchone()[0])
        db.close()

    def test_grid_and_cycles_across_week_and_midnight(self):
        db = duckdb.connect()
        db.execute("CREATE TEMP VIEW hourly_input AS SELECT * FROM (VALUES "
                   "(TIMESTAMP '2024-01-08 04:00:00', TIMESTAMP '2024-01-07 23:00:00', 1), "
                   "(TIMESTAMP '2024-01-08 05:00:00', TIMESTAMP '2024-01-08 00:00:00', 1)) "
                   "v(hour_utc, hour_local, zone_id)")
        db.execute("CREATE TEMP VIEW zone_lookup AS SELECT 1 AS zone_id, 'Manhattan' AS borough")
        calendar_base(db)
        rows = db.execute("SELECT local_hour, local_weekday, hour_cos, weekday_cos FROM feature_base ORDER BY hour_utc").fetchall()
        self.assertEqual([(r[0], r[1]) for r in rows], [(23, 6), (0, 0)])
        self.assertGreater(rows[0][2], .96)
        self.assertGreater(rows[0][3], .62)
        self.assertAlmostEqual(rows[1][2], 1)
        self.assertAlmostEqual(rows[1][3], 1)
        db.close()

    def test_demand_uses_elapsed_utc_and_complete_history(self):
        db = duckdb.connect()
        # A continuous UTC sequence crosses the spring DST jump in local time.
        cols = ", ".join(f"n::BIGINT AS {name}{suffix}" for name in
                         ("pickups_yellow", "pickups_fhvhv", "pickups")
                         for suffix in ("", "_q1", "_q2", "_q3", "_q4"))
        db.execute(f"""CREATE TEMP VIEW feature_base AS SELECT 1 AS zone_id,
            TIMESTAMP '2024-03-03 14:00:00' + n * INTERVAL '1 hour' AS hour_utc,
            {cols} FROM range(172) t(n)""")
        demand_history(db)
        row = db.execute("""SELECT yellow_pickup_lag1, yellow_pickup_lag24,
            yellow_pickup_lag168, yellow_pickup_mean3, yellow_pickup_trend,
            yellow_q1_lag1 FROM demand_features WHERE hour_utc = TIMESTAMP '2024-03-10 14:00:00'""").fetchone()
        self.assertEqual(row, (167, 144, 0, 166, 2, 167))
        self.assertIsNone(db.execute("SELECT yellow_pickup_mean24 FROM demand_features ORDER BY hour_utc LIMIT 1").fetchone()[0])
        db.execute("CREATE TEMP TABLE original_base AS SELECT * FROM feature_base")
        db.execute("CREATE OR REPLACE TEMP VIEW feature_base AS SELECT * REPLACE "
                   "(CASE WHEN hour_utc = TIMESTAMP '2024-03-10 12:00:00' THEN NULL ELSE pickups_yellow END AS pickups_yellow) "
                   "FROM original_base")
        demand_history(db)
        self.assertIsNone(db.execute("SELECT yellow_pickup_mean3 FROM demand_features "
                                     "WHERE hour_utc = TIMESTAMP '2024-03-10 14:00:00'").fetchone()[0])
        db.close()


if __name__ == "__main__":
    unittest.main()
