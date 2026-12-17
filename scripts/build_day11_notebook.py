"""Bundle Train quota selection and the private validation comparison."""

import argparse

from scripts.build_day08_notebook import FILES as BASE_FILES, ROOT, build_validation


DEST = ROOT / "artifacts" / "kaggle" / "day11"
FILES = (*BASE_FILES, "sql/04_copurchases.sql", "sql/05_age_popularity.sql",
         "sql/06_product_variants.sql", "src/copurchase.py", "src/expanded.py", "src/day11.py")


def build(owner, dest=DEST):
    build_validation(owner, dest, "11", FILES, """# H&M · Candidate retrieval at 200 slots
Set C3 quotas using four training weeks, then compare B2 and C3 on validation.
DuckDB and Python construct rankings. CUDA verifies all buyer scores on validation.
Keep the inputs private. Export only aggregate counts and scores.
""", show='print(report["weekly_mean"], report["selected_pool"])')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", required=True, help="Kaggle account owning Days 2 and 4")
    build(parser.parse_args().owner)
    print(DEST)
