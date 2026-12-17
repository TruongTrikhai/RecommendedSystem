"""Package the private, three-configuration comparison with the Day 13 model."""

import argparse

from scripts.build_day08_notebook import ROOT, build_validation
from scripts.build_day13_notebook import FILES as RANKER_FILES


DEST = ROOT / "artifacts" / "kaggle" / "day14"
FILES = (*RANKER_FILES, "sql/04_copurchases.sql", "src/day14.py")


def build(owner, dest=DEST):
    build_validation(owner, dest, "14", FILES, """# H&M · Validation model comparison
Replay the Day 13 model, then compare two more truncation levels with B0, B1 and B2.
Use the GPU for fitting, sorting and score verification. Keep both new models private.
Only download validation_comparison.json.
""", with_ranker=True, show='print(report["selection"], report["weekly_mean"])')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", required=True, help="Kaggle owner of Days 2, 4, 12 and 13")
    build(parser.parse_args().owner)
    print(DEST)
