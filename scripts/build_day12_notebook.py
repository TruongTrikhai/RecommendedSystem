"""Package the private, batched B2 feature store with a required GPU audit."""

import argparse

from scripts.build_day08_notebook import FILES as BASE_FILES, ROOT, build_validation


DEST = ROOT / "artifacts" / "kaggle" / "day12"
FILES = (*BASE_FILES, "sql/04_copurchases.sql", "src/copurchase.py",
         "sql/07_candidate_features.sql", "src/candidate_features.py", "src/day12.py")


def build(owner, dest=DEST):
    build_validation(owner, dest, "12", FILES, """# H&M · B2 features for learned ranking
Build private train and validation Parquet partitions. Keep complete buyer groups together.
DuckDB and NumPy build and read back each batch. PyTorch on CUDA verifies buyer scores.
Download only the aggregate audit. Customer and article IDs stay on Kaggle.
""", show='print(report["totals"])')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", required=True, help="Kaggle account owning Days 2 and 4")
    build(parser.parse_args().owner)
    print(DEST)
