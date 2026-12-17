"""Package only the saved-output review and the public Day 19 metrics."""

import argparse

from scripts.build_day08_notebook import ROOT, build_private


DEST = ROOT / "artifacts" / "kaggle" / "day20"
FILES = ("src/__init__.py", "src/protocol.py", "src/day20.py", "reports/day-19/metrics.json")


def build(owner, dest=DEST):
    build_private(owner, dest, "20", FILES, """# H&M · Review saved errors
Read only the two saved Day 19 tables and verify their aggregate reference.
Keep the 30 case notes private. Publish counts only. Use CUDA to check the error breakdown.
""", {"19-test": "scores.parquet"}, "day20", verbatim=True,
                  show='print(report["overall"], report["gpu_check"])')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", required=True)
    build(parser.parse_args().owner)
    print(DEST)
