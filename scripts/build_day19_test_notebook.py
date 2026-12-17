"""Bundle the authorized R2 comparison once. Never use this builder for routine replays."""

import argparse

from scripts.build_day08_notebook import ROOT, build_private
from scripts.build_day19_notebook import FILES as PROBE_FILES
from src import day19


DEST = ROOT / "artifacts" / "kaggle" / "day19-test"
FILES = (*PROBE_FILES, "src/day19.py", "frozen-r2.json", "reports/day-19/original_gate.json",
         "reports/day-19/coverage.json")


def build(owner, dest=DEST):
    day19.available()
    dest.mkdir(parents=True, exist_ok=False)
    build_private(owner, dest, "19-test", FILES, """# H&M · One reserved evaluation
Run once under the published R2 amendment. Keep both Parquet files private.
Use the saved outputs for any later analysis. Do not repeat the evaluation.
""", {"02": "development/transactions.parquet", "14": "L3.txt"}, "day19",
                  verbatim=True, show='print(report["buyers"], report["decision"])')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", required=True)
    build(parser.parse_args().owner)
    print(DEST)
