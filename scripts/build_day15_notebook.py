"""Bundle the private repeat-feature ablation and policy replay on validation."""

import argparse

from scripts.build_day08_notebook import ROOT, build_validation
from scripts.build_day14_notebook import FILES as COMPARISON_FILES


DEST = ROOT / "artifacts" / "kaggle" / "day15"
FILES = (*COMPARISON_FILES, "src/decomposition.py", "src/day15.py")


def build(owner, dest=DEST):
    build_validation(owner, dest, "15", FILES, """# H&M · Repeat features and policy checks
Refit the selected LambdaRank configuration without direct repeat features on GPU.
Verify scores and decompose weekly validation changes by recency.
Keep the model private. Download only the aggregate ablation.json file.
""", with_comparison=True, show='print(report["policy"], report["weekly_mean"])')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", required=True, help="Kaggle owner of Days 2, 4, 12–14")
    build(parser.parse_args().owner)
    print(DEST)
