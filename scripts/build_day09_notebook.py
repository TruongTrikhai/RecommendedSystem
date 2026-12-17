"""Package B1 and B2 with the same private validation inputs as Day 8."""

import argparse

from scripts.build_day08_notebook import FILES as BASE_FILES, ROOT, build_validation


DEST = ROOT / "artifacts" / "kaggle" / "day09"
FILES = (*BASE_FILES, "sql/04_copurchases.sql", "src/copurchase.py", "src/day09.py")


def build(owner, dest=DEST):
    build_validation(owner, dest, "09", FILES, """# H&M · Same-day co-purchases
Compare B1 and B2 under a common candidate limit on the three validation weeks.
Count purchases recovered and displaced. CUDA verifies every buyer's scores.
Replay B2 with B0 for the 31-90 day group to measure the mixed top-12 coverage.
Only aggregate results leave this private notebook.
""")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", required=True, help="Kaggle username for Days 2 and 4")
    build(parser.parse_args().owner)
    print(DEST)
