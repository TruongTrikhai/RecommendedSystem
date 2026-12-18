"""Check the proposed homepage experiment with synthetic events only."""

from datetime import UTC, datetime, timedelta
from math import erfc, sqrt
from pathlib import Path

import duckdb


SQL = Path(__file__).resolve().parents[1] / "sql"
DEMO = "synthetic-homepage"
T0 = datetime(2030, 1, 1, 12, tzinfo=UTC)
END = T0 + timedelta(days=7)


def allocation_p_value(a, b):
    """Pearson check for a 50/50 allocation. Skip the approximation for tiny examples."""
    if a + b < 10:
        return None
    return erfc(abs(a - b) / sqrt(2 * (a + b)))


def summarize(db, experiment_id, complete_through):
    """Require complete event feeds through the last follow-up before reporting counts."""
    if complete_through.utcoffset() is None:
        raise ValueError("Supply a timezone-aware event watermark")
    query = (SQL / "09_experiment_cohort.sql").read_text(encoding="utf-8")
    db.execute("CREATE OR REPLACE TEMP TABLE cohort AS " + query, {"experiment_id": experiment_id})
    screened, eligible, a, b, invalid, gaps, late = db.execute("""
        SELECT count(*), countif(eligible), countif(arm = 'A'), countif(arm = 'B'),
               countif(arm IS NOT NULL AND
                   (NOT eligible OR assigned_at < opened_at OR first_status IS NULL OR invalid_event)),
               countif(eligible AND arm IS NULL),
               countif(followup_end > ?)
        FROM cohort
    """, [complete_through]).fetchone()
    if invalid or gaps:
        raise ValueError(f"Invalid assignments or deliveries: {invalid}. Eligible but unassigned: {gaps}")
    if not a or not b:
        raise ValueError("Both arms need assigned customers")
    p_value = allocation_p_value(a, b)
    if p_value is not None and p_value < .001:
        raise ValueError("Sample ratio mismatch. Investigate allocation before reading outcomes")
    if late:
        raise ValueError("Incomplete seven-day follow-up")

    result = db.execute("""
        SELECT arm, count(*) AS assigned, countif(exposed) AS exposed,
               countif(clicked) AS clicked, countif(bought) AS buyers,
               countif(exposed AND bought) AS exposed_buyers,
               countif(first_status <> 'loaded') AS first_failures,
               quantile_disc(first_latency_ms, .95) AS p95_ms,
               countif(bought) / count(*) AS purchase_rate
        FROM cohort
        WHERE arm IS NOT NULL
        GROUP BY arm ORDER BY arm
    """)
    names = [column[0] for column in result.description[1:]]
    arms = {arm: dict(zip(names, values, strict=True)) for arm, *values in result.fetchall()}
    return {"screened": screened, "eligible": eligible, "allocation_p": p_value, "arms": arms}


def load_example(db):
    """Ten fictional visitors. Two B buyers never see the list."""
    db.execute((SQL / "08_experiment_events.sql").read_text(encoding="utf-8"))
    opened = T0 - timedelta(seconds=1)
    ages = {"a1": 1, "a2": 7, "a3": 8, "a4": 30, "b1": 31, "b2": 90,
            "b3": 15, "b4": 2, "lapsed": 91, "new": None}
    db.executemany("INSERT INTO homepage_entries VALUES (?, ?, ?, ?)", [
        (DEMO, key, opened, opened - timedelta(days=days) if days else None)
        for key, days in ages.items()
    ])
    versions = {"A": "B0-v1", "B": "R2-v1"}
    shown = T0 + timedelta(seconds=1)
    for arm, version in versions.items():
        for i in range(1, 5):
            key = f"{arm.lower()}{i}"
            db.execute("INSERT INTO assignments VALUES (?, ?, ?, ?, ?, ?)",
                       [DEMO, key, T0, arm, version, key])
            status = "error" if key == "b1" else "loaded"
            visible = None if key in ("b1", "b2") else shown
            db.execute("INSERT INTO deliveries VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                       [DEMO, key, key, version, T0, status, 100 + 10 * i, visible])
    # A repeat visit uses the same assignment. Neither clicks nor orders multiply a customer.
    later = T0 + timedelta(days=1)
    db.execute("INSERT INTO deliveries VALUES (?, 'again', 'a1', 'B0-v1', ?, 'loaded', 90, ?)",
               [DEMO, later, later + timedelta(seconds=1)])
    db.executemany("INSERT INTO list_clicks VALUES (?, ?, ?, ?, ?)", [
        (DEMO, f"click-{i}", request, later + timedelta(seconds=5), i)
        for i, request in enumerate(("a1", "again", "a4", "b3"), 1)
    ])
    db.executemany("INSERT INTO paid_orders VALUES (?, ?, ?)", [
        (f"order-{i}", key, T0 + timedelta(hours=i))
        for i, key in enumerate(("a1", "a2", "a1", "b1", "b2", "new"), 1)
    ])


def main():
    with duckdb.connect() as db:
        load_example(db)
        report = summarize(db, DEMO, END)
    print("Synthetic event example only | no H&M data or live experiment")
    print(f"Screened {report['screened']} | eligible {report['eligible']}")
    for arm, row in report["arms"].items():
        print(f"{arm} | assigned {row['assigned']} | exposed {row['exposed']} | "
              f"clicked {row['clicked']} | buyers {row['buyers']} | "
              f"purchase rate {row['purchase_rate']:.1%} | "
              f"buyers among exposed {row['exposed_buyers']}/{row['exposed']} | "
              f"first failures {row['first_failures']} | p95 {row['p95_ms']} ms")


if __name__ == "__main__":
    main()
