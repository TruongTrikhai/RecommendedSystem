"""Package the checked-in Day 2 source for an offline, private Kaggle run."""

import argparse
import json
from pathlib import Path
from textwrap import dedent


ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "artifacts" / "kaggle" / "day02"


def cell(name, source, kind="code"):
    body = dict(id=name, cell_type=kind, metadata={}, source=source.strip().splitlines(True))
    if kind == "code":
        body.update(execution_count=None, outputs=[])
    return body


def build(owner, dest=DEST):
    cells = [
        cell("intro", """# H&M · Day 2
Prepare Parquet files and verify references. The reserved week is checked only for
date boundaries and row conservation. Keep this notebook and its outputs private.
""", "markdown"),
        cell("setup", dedent("""
            import os
            import subprocess
            import sys
            import tempfile
            from pathlib import Path
            import duckdb

            slug = "h-and-m-personalized-fashion-recommendations"
            base = Path("/kaggle/input")
            candidates = [base / slug, base / "competitions" / slug]
            source = next((p for p in candidates if (p / "transactions_train.csv").is_file()), None)
            if source is None:
                raise FileNotFoundError("Attach the H&M competition data to this private notebook.")
            print("DuckDB", duckdb.__version__, "Python", sys.version.split()[0])
            package = tempfile.TemporaryDirectory()
            os.chdir(package.name)
            Path("src").mkdir()
        """)),
    ]
    # Bundle only these text files, never credentials or local data.
    for filename in ("config.toml", "src/__init__.py", "src/protocol.py", "src/day02.py"):
        source = (ROOT / filename).read_text(encoding="utf-8")
        cells.append(cell(Path(filename).stem, f"%%writefile {filename}\n{source}"))
    cells.append(cell("prepare", dedent("""
        output = Path("/kaggle/working/hm_day02")
        subprocess.run(
            [sys.executable, "-m", "src.day02", "--source", str(source), "--output", str(output)],
            check=True,
        )
        print("Quality checks passed. Use only the development file for analysis.")
        print((output / "quality.json").read_text())
    """)))
    notebook = {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}},
        "cells": cells,
    }
    metadata = {
        "id": f"{owner}/hm-personalization-day-02",
        "title": "HM Personalization Day 02",
        "code_file": "day02.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": False,
        "enable_internet": False,
        "competition_sources": ["h-and-m-personalized-fashion-recommendations"],
        "dataset_sources": [],
        "kernel_sources": [],
    }
    dest.mkdir(parents=True, exist_ok=True)
    for name, data in (("day02.ipynb", notebook), ("kernel-metadata.json", metadata)):
        (dest / name).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", required=True, help="Your Kaggle username")
    build(parser.parse_args().owner)
    print(DEST)
