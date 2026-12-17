"""Identify the selected private model using validation features without reading targets."""

import argparse

from scripts.build_day08_notebook import ROOT, build_private


DEST = ROOT / "artifacts" / "kaggle" / "day16"
FILES = (
    "config.toml", "src/__init__.py", "src/protocol.py", "src/baselines.py",
    "src/copurchase.py", "src/candidate_features.py", "src/ranker.py", "src/model_identity.py",
)


def build(owner, dest=DEST):
    build_private(owner, dest, "16", FILES, """# H&M · Identify the Day 14 model
Read the saved winner and the three validation feature partitions. Use CUDA for stable
sorting. Verify top-12 catalog and repeat counts before exporting the model checksum.
Keep all weights and buyer-level data private.
""", {"12": "candidate_audit.json", "14": "validation_comparison.json"},
                  "model_identity", show='print(report["trial"], report["weeks"])')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", required=True, help="Kaggle owner of Days 12 and 14")
    build(parser.parse_args().owner)
    print(DEST)
