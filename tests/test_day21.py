"""Synthetic checks for the proposed homepage experiment's event contract."""

import json
import unittest
from datetime import timedelta
from pathlib import Path

import duckdb

from src.day21 import DEMO, END, T0, allocation_p_value, load_example, summarize


class ExperimentEventsTests(unittest.TestCase):
    def setUp(self):
        self.db = duckdb.connect()
        self.addCleanup(self.db.close)
        load_example(self.db)

    def report(self, watermark=END):
        return summarize(self.db, DEMO, watermark)

    def test_conversion_includes_unseen_and_failed_displays(self):
        report = self.report()
        self.assertEqual((report["screened"], report["eligible"]), (10, 8))
        a, b = report["arms"].values()
        for arm in (a, b):
            self.assertEqual((arm["assigned"], arm["buyers"], arm["purchase_rate"]), (4, 2, .5))
        self.assertEqual((a["exposed"], a["clicked"], a["exposed_buyers"]), (4, 2, 2))
        self.assertEqual((b["exposed"], b["clicked"], b["exposed_buyers"]), (2, 1, 0))
        self.assertEqual((b["first_failures"], b["p95_ms"]), (1, 140))
        self.assertEqual(self.db.execute("""
            SELECT first_status, exposed, bought FROM cohort
            WHERE customer_key IN ('b1', 'b2') ORDER BY customer_key
        """).fetchall(), [("error", False, True), ("loaded", False, True)])

    def test_recency_is_frozen_at_first_open(self):
        self.report()
        groups = dict(self.db.execute("SELECT customer_key, recency_group FROM cohort").fetchall())
        self.assertEqual(groups, {"a1": "1-7", "a2": "1-7", "a3": "8-30", "a4": "8-30",
                                  "b1": "31-90", "b2": "31-90", "b3": "8-30", "b4": "1-7",
                                  "lapsed": None, "new": None})
        self.db.execute("""
            UPDATE homepage_entries SET last_paid_at = last_paid_at - INTERVAL '1 microsecond'
            WHERE customer_key = 'b2'
        """)
        with self.assertRaisesRegex(ValueError, "Invalid assignments"):
            self.report()

    def test_payment_window_includes_assignment_and_excludes_day_seven(self):
        tick = timedelta(microseconds=1)
        self.db.executemany("INSERT INTO paid_orders VALUES (?, ?, ?)", [
            ("early", "a3", T0 - tick), ("start", "a4", T0),
            ("last", "b3", END - tick), ("end", "b4", END),
        ])
        self.report()
        self.assertEqual(dict(self.db.execute("""
            SELECT customer_key, bought FROM cohort WHERE customer_key IN ('a3','a4','b3','b4')
        """).fetchall()), {"a3": False, "a4": True, "b3": True, "b4": False})

    def test_return_visits_and_orders_do_not_duplicate_buyers(self):
        before = self.report()
        self.db.execute("INSERT INTO paid_orders VALUES ('repeat', 'b2', ?)", [T0])
        self.db.execute("INSERT INTO list_clicks VALUES (?, 'again-2', 'again', ?, 12)",
                        [DEMO, T0 + timedelta(days=2)])
        self.db.execute("INSERT INTO deliveries VALUES (?, 'retry', 'b2', 'R2-v1', ?, 'loaded', 1, ?)",
                        [DEMO, END - timedelta(seconds=1), END])
        self.assertEqual(self.report(), before)

    def test_separate_experiment_has_no_effect(self):
        before = self.report()
        self.db.execute("INSERT INTO homepage_entries VALUES ('other', 'a1', ?, ?)",
                        [T0, T0 - timedelta(days=2)])
        self.db.execute("INSERT INTO assignments VALUES ('other', 'a1', ?, 'B', 'R2-v1', 'a1')", [T0])
        self.assertEqual(self.report(), before)

    def test_missing_assignment_is_a_quality_issue(self):
        self.db.execute("INSERT INTO homepage_entries VALUES (?, 'gap', ?, ?)",
                        [DEMO, T0, T0 - timedelta(days=1)])
        with self.assertRaisesRegex(ValueError, "Eligible but unassigned: 1"):
            self.report()

    def test_missing_terminal_event_differs_from_an_explicit_failure(self):
        self.db.execute("INSERT INTO homepage_entries VALUES (?, 'extra', ?, ?)",
                        [DEMO, T0, T0 - timedelta(days=1)])
        self.db.execute("INSERT INTO assignments VALUES (?, 'extra', ?, 'B', 'R2-v1', 'missing')",
                        [DEMO, T0])
        with self.assertRaisesRegex(ValueError, "Invalid assignments or deliveries: 1"):
            self.report()
        self.db.execute("""
            INSERT INTO deliveries VALUES (?, 'missing', 'extra', 'R2-v1', ?, 'timeout', 2000, NULL)
        """, [DEMO, T0])
        b = self.report()["arms"]["B"]
        self.assertEqual((b["assigned"], b["first_failures"], b["p95_ms"]), (5, 2, 2000))

    def test_assignment_and_order_ids_are_unique(self):
        with self.assertRaises(duckdb.ConstraintException):
            self.db.execute("INSERT INTO assignments VALUES (?, 'a1', ?, 'B', 'R2-v1', 'flip')",
                            [DEMO, T0])
        with self.assertRaises(duckdb.ConstraintException):
            self.db.execute("INSERT INTO paid_orders VALUES ('order-1', 'a1', ?)", [T0])

    def test_reject_wrong_version_on_return(self):
        self.db.execute("""
            INSERT INTO deliveries VALUES (?, 'switched', 'a1', 'R2-v1', ?, 'loaded', 120, NULL)
        """, [DEMO, T0 + timedelta(hours=12)])
        with self.assertRaisesRegex(ValueError, "Invalid assignments or deliveries"):
            self.report()

    def test_reject_click_without_exposure(self):
        self.db.execute("INSERT INTO list_clicks VALUES (?, 'ghost', 'b1', ?, 4)",
                        [DEMO, T0 + timedelta(hours=1)])
        with self.assertRaisesRegex(ValueError, "Invalid assignments or deliveries"):
            self.report()

    def test_every_customer_requires_full_followup(self):
        with self.assertRaisesRegex(ValueError, "timezone"):
            self.report(END.replace(tzinfo=None))
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.report(END - timedelta(microseconds=1))
        self.assertEqual(self.report(END)["eligible"], 8)
        self.db.execute("INSERT INTO homepage_entries VALUES (?, 'late', ?, ?)",
                        [DEMO, END, T0])
        self.db.execute("INSERT INTO assignments VALUES (?, 'late', ?, 'A', 'B0-v1', 'last')",
                        [DEMO, END])
        self.db.execute("""
            INSERT INTO deliveries VALUES (?, 'last', 'late', 'B0-v1', ?, 'loaded', 50, NULL)
        """, [DEMO, END])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.report(END)
        self.assertEqual(self.report(END + timedelta(days=7))["eligible"], 9)

    def test_allocation_check_uses_assignments(self):
        self.assertIsNone(self.report()["allocation_p"])
        self.assertEqual(allocation_p_value(100, 100), 1)
        self.assertAlmostEqual(allocation_p_value(55, 45), .317310508, places=8)
        self.assertLess(allocation_p_value(80, 20), .001)
        self.db.execute("""
            INSERT INTO homepage_entries
            SELECT ?, 'extra' || i, ?, ? FROM range(24) t(i)
        """, [DEMO, T0, T0 - timedelta(days=1)])
        self.db.execute("""
            INSERT INTO assignments
            SELECT ?, 'extra' || i, ?, 'B', 'R2-v1', 'extra' || i FROM range(24) t(i)
        """, [DEMO, T0])
        self.db.execute("""
            INSERT INTO deliveries
            SELECT ?, 'extra' || i, 'extra' || i, 'R2-v1', ?, 'error', 100, NULL FROM range(24) t(i)
        """, [DEMO, T0])
        with self.assertRaisesRegex(ValueError, "Sample ratio mismatch"):
            self.report()

    def test_treatment_matches_the_amended_policy(self):
        path = Path(__file__).resolve().parents[1] / "frozen-r2.json"
        policy = json.loads(path.read_bytes())["policy"]
        self.assertEqual(set(policy["routes"].values()), {"R2"})
        self.assertEqual(self.db.execute("""
            SELECT DISTINCT policy_version FROM assignments WHERE arm = 'B'
        """).fetchall(), [(policy["variant"] + "-v1",)])
