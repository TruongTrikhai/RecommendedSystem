"""Package an independent last-week audit with the same private inputs."""

import argparse

from scripts.build_day08_notebook import FILES as BASE_FILES, ROOT, build_validation


DEST = ROOT / "artifacts" / "kaggle" / "day10"
FILES = (*BASE_FILES, "sql/04_copurchases.sql", "src/copurchase.py",
         "src/reference_week.py", "src/day10.py")


def build(owner, dest=DEST):
    build_validation(owner, dest, "10", FILES, """# H&M · Independent validation audit
Rebuild the final validation week directly from development transactions in Python.
Compare every ranking and buyer score, then cross-check item gains and losses on CUDA.
Only aggregate checks leave this private notebook.
""", show='print(report["overall"], report["gpu_check"], report["runtime"])')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", required=True, help="Kaggle username for Days 2 and 4")
    build(parser.parse_args().owner)
    print(DEST)
