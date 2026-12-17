"""Package only the exploratory validation analysis for an offline GPU notebook."""

import argparse

from scripts.build_day08_notebook import ROOT, build_private
from scripts.build_day17_notebook import FILES as REPLAY_FILES
from src import coverage_probe, day16


DEST = ROOT / "artifacts" / "kaggle" / "day19"
FILES = (*REPLAY_FILES, "src/validation_report.py", "src/coverage_probe.py", coverage_probe.REFERENCE)


def build(owner, dest=DEST):
    if day16.verify()["test"]["status"] != "blocked":
        raise ValueError("This analysis is for a blocked comparison only")
    build_private(owner, dest, "19", FILES, """# H&M · Validation coverage sensitivity
Keep the Test week closed. Use only the development file and the Day 14 model.
Protect one, two or four historical articles in the top 12. Keep B2 retrieval fixed.
Use CUDA for sorting and independent scoring. Export validation aggregates only.
""", {"02": "development/transactions.parquet", "14": "L3.txt"}, "coverage_probe",
                  verbatim=True, show='print(report["summary"])')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", required=True, help="Kaggle owner of Days 2 and 14")
    build(parser.parse_args().owner)
    print(DEST)
