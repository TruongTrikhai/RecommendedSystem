"""Build a private segment audit using only Day 4 outputs."""

import argparse
import json
from textwrap import dedent

from scripts.build_day02_notebook import ROOT, cell


DEST = ROOT / "artifacts" / "kaggle" / "day05"


def build(owner, dest=DEST):
    cells = [
        cell("intro", """# H&M · Weekly purchase behavior by recency
DuckDB computes group totals, rates and weekly changes. CUDA independently
checks the group counts. The only input is the private Day 4 notebook.
""", "markdown"),
        cell("setup", dedent("""
            import os
            import subprocess
            import sys
            import tempfile
            from pathlib import Path
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError("Enable the GPU accelerator for this audit")
            print("CUDA device:", torch.cuda.get_device_name(0))
            base = Path("/kaggle/input")
            slug = "hm-personalization-day-04"
            roots = [base / slug, *base.glob("notebooks/*/" + slug),
                     *base.glob("kernels/*/" + slug), *base.glob("*/" + slug)]
            day04 = next((root / "hm_day04" for root in roots
                          if (root / "hm_day04/weekly_outcomes.parquet").is_file()), None)
            if day04 is None:
                raise FileNotFoundError("Attach the private Day 4 notebook output.")
            package = tempfile.TemporaryDirectory()
            os.chdir(package.name)
            Path("src").mkdir()
            Path("sql").mkdir()
        """)),
    ]
    for filename in (
        "config.toml", "src/__init__.py", "src/protocol.py",
        "src/day05.py", "src/gpu_segments.py", "sql/03_segments.sql",
    ):
        source = (ROOT / filename).read_text(encoding="utf-8")
        name = filename.replace("/", "-").replace(".", "-")
        cells.append(cell(name, f"%%writefile {filename}\n{source}"))
    cells.append(cell("prepare", dedent("""
        subprocess.run([
            sys.executable, "-m", "src.day05", "--verify-gpu",
            "--day04", str(day04), "--output", "/kaggle/working/hm_day05",
        ], check=True)
    """)))
    notebook = {
        "nbformat": 4, "nbformat_minor": 5, "cells": cells,
        "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}},
    }
    metadata = {
        "id": f"{owner}/hm-personalization-day-05",
        "title": "HM Personalization Day 05",
        "code_file": "day05.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": False,
        "competition_sources": [],
        "dataset_sources": [],
        "kernel_sources": [f"{owner}/hm-personalization-day-04"],
    }
    dest.mkdir(parents=True, exist_ok=True)
    for name, data in (("day05.ipynb", notebook), ("kernel-metadata.json", metadata)):
        (dest / name).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", required=True, help="Kaggle username for Days 4 and 5")
    build(parser.parse_args().owner)
    print(DEST)
