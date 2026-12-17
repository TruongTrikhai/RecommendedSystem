"""Bundle a private GPU audit with validation inputs only."""

import argparse

from scripts.build_day08_notebook import ROOT, build_private
from scripts.build_day17_notebook import FILES as REPLAY_FILES
from src import day18


DEST = ROOT / "artifacts" / "kaggle" / "day18"
FILES = (*REPLAY_FILES, "src/validation_report.py", "src/day18.py", day18.REPLAY, day18.COUNTS)


def build(owner, dest=DEST):
    day18.inputs()
    build_private(owner, dest, "18", FILES, """# H&M · Validation audit
Rebuild candidates on a separate 90-day history for each validation date.
Compare fresh CUDA rankings to a CPU replay of the saved validation features.
Keep all purchases, model weights and buyer scores private.
""", {"02": "development/transactions.parquet", "12": "candidate_audit.json", "14": "L3.txt"},
                  "day18", verbatim=True, show='print(report["sort_device"], report["total_seconds"])')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", required=True, help="Kaggle owner of Days 2, 12 and 14")
    build(parser.parse_args().owner)
    print(DEST)
