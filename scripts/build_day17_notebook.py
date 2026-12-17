"""Bundle the validation replay with the exact public evidence used for selection."""

import argparse

from scripts.build_day08_notebook import ROOT, build_private
from src.day16 import INPUTS, verify


DEST = ROOT / "artifacts" / "kaggle" / "day17"
FILES = (
    "frozen.json", *INPUTS, "sql/01_customer_week.sql", "sql/02_weekly_outcomes.sql",
    "src/__init__.py", "src/day02.py", "src/day08.py", "src/day13.py", "src/day14.py",
    "src/day15.py", "src/day16.py", "src/day17.py", "src/decomposition.py",
    "src/model_identity.py", "src/gpu_metrics.py",
)


def build(owner, dest=DEST):
    verify()
    build_private(owner, dest, "17", FILES, """# H&M · Validation replay
Use the development file and the frozen L3 weights. Rebuild the three validation weeks
from SQL. Sort scores and check buyer metrics on CUDA. Export aggregates only.
""", {"02": "development/transactions.parquet", "14": "L3.txt"}, "day17", verbatim=True,
                  show='print(report["weekly_mean"], report["identical_scores"])')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", required=True, help="Kaggle owner of Days 2 and 14")
    build(parser.parse_args().owner)
    print(DEST)
