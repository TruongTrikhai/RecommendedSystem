"""Bundle the weekly SQL and GPU audit for a private Kaggle notebook."""

import argparse
import json
from textwrap import dedent

from scripts.build_day02_notebook import ROOT, cell


DEST = ROOT / "artifacts" / "kaggle" / "day03"


def build(owner, dest=DEST):
    cells = [
        cell("intro", """# H&M · Weekly customer history
DuckDB builds the customer-week table. PyTorch on CUDA independently checks every
eligible pair against the development transactions. Keep the output private.
""", "markdown"),
        cell("setup", dedent("""
            import os
            import subprocess
            import sys
            import tempfile
            from pathlib import Path
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError("A Kaggle GPU is required for the independent audit.")
            print("CUDA device:", torch.cuda.get_device_name(0))
            base = Path("/kaggle/input")
            slug = "hm-personalization-day-02"
            roots = [base / slug, *base.glob("notebooks/*/" + slug),
                     *base.glob("kernels/*/" + slug), *base.glob("*/" + slug)]
            candidates = [root / "hm_day02" for root in roots]
            source = next((p for p in candidates
                           if (p / "development" / "transactions.parquet").is_file()), None)
            if source is None:
                raise FileNotFoundError("Attach the private Day 2 notebook output.")
            package = tempfile.TemporaryDirectory()
            os.chdir(package.name)
            Path("src").mkdir()
            Path("sql").mkdir()
        """)),
    ]
    for filename in (
        "config.toml", "src/__init__.py", "src/protocol.py", "src/day02.py",
        "src/day03.py", "src/gpu_check.py", "sql/01_customer_week.sql",
    ):
        source = (ROOT / filename).read_text(encoding="utf-8")
        name = filename.replace("/", "-").replace(".", "-")
        cells.append(cell(name, f"%%writefile {filename}\n{source}"))
    cells.append(cell("prepare", dedent("""
        output = Path("/kaggle/working/hm_day03")
        subprocess.run([
            sys.executable, "-m", "src.day03", "--verify-gpu",
            "--source", str(source), "--output", str(output),
        ], check=True)
    """)))
    notebook = {
        "nbformat": 4, "nbformat_minor": 5, "cells": cells,
        "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}},
    }
    metadata = {
        "id": f"{owner}/hm-personalization-day-03",
        "title": "HM Personalization Day 03",
        "code_file": "day03.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": False,
        "competition_sources": [],
        "dataset_sources": [],
        "kernel_sources": [f"{owner}/hm-personalization-day-02"],
    }
    dest.mkdir(parents=True, exist_ok=True)
    for name, data in (("day03.ipynb", notebook), ("kernel-metadata.json", metadata)):
        (dest / name).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", required=True, help="Kaggle username for Day 2 and Day 3")
    build(parser.parse_args().owner)
    print(DEST)
