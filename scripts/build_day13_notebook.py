"""Bundle one private LambdaRank run using the saved Day 12 B2 partitions."""

import argparse

from scripts.build_day08_notebook import FILES as BASE_FILES, ROOT, build_validation


DEST = ROOT / "artifacts" / "kaggle" / "day13"
FILES = (*BASE_FILES, "src/copurchase.py", "src/candidate_features.py",
         "src/ranker.py", "src/day13.py")


def build(owner, dest=DEST):
    build_validation(owner, dest, "13", FILES, """# H&M · Can LambdaRank improve on B2?
Fit one configuration on four training weeks. Rerank every validation list.
Use the GPU for score verification and request the LightGBM GPU learner.
Keep the model private. Download only the aggregate validation report.
""", with_candidates=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", required=True, help="Kaggle owner of Days 2, 4 and 12")
    build(parser.parse_args().owner)
    print(DEST)
