"""Build the private GPU notebook with both upstream notebook outputs attached."""

import argparse
import json
from textwrap import dedent

from scripts.build_day02_notebook import ROOT, cell


DEST = ROOT / "artifacts" / "kaggle" / "day04"


def build(owner, dest=DEST):
    cells = [
        cell("intro", """# H&M · Seven-day outcomes
Attach purchase labels for the four training and three validation weeks.
The CUDA check independently reconstructs each label. Keep both tables private.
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

            def upstream(day, filename):
                base = Path("/kaggle/input")
                slug = "hm-personalization-day-" + day
                roots = [base / slug, *base.glob("notebooks/*/" + slug),
                         *base.glob("kernels/*/" + slug), *base.glob("*/" + slug)]
                for root in roots:
                    folder = root / ("hm_day" + day)
                    if (folder / filename).is_file():
                        return folder
                raise FileNotFoundError(f"Attach the private Day {day} notebook output")

            day02 = upstream("02", "development/transactions.parquet")
            day03 = upstream("03", "customer_week.parquet")
            package = tempfile.TemporaryDirectory()
            os.chdir(package.name)
            Path("src").mkdir()
            Path("sql").mkdir()
        """)),
    ]
    for filename in (
        "config.toml", "src/__init__.py", "src/protocol.py", "src/day02.py",
        "src/day04.py", "src/gpu_outcomes.py", "sql/02_weekly_outcomes.sql",
    ):
        source = (ROOT / filename).read_text(encoding="utf-8")
        name = filename.replace("/", "-").replace(".", "-")
        cells.append(cell(name, f"%%writefile {filename}\n{source}"))
    cells.append(cell("prepare", dedent("""
        subprocess.run([
            sys.executable, "-m", "src.day04", "--verify-gpu",
            "--day02", str(day02), "--day03", str(day03),
            "--output", "/kaggle/working/hm_day04",
        ], check=True)
    """)))
    notebook = {
        "nbformat": 4, "nbformat_minor": 5, "cells": cells,
        "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}},
    }
    metadata = {
        "id": f"{owner}/hm-personalization-day-04",
        "title": "HM Personalization Day 04",
        "code_file": "day04.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": False,
        "competition_sources": [],
        "dataset_sources": [],
        "kernel_sources": [f"{owner}/hm-personalization-day-{d}" for d in ("02", "03")],
    }
    dest.mkdir(parents=True, exist_ok=True)
    for name, data in (("day04.ipynb", notebook), ("kernel-metadata.json", metadata)):
        (dest / name).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", required=True, help="Kaggle username for Days 2–4")
    build(parser.parse_args().owner)
    print(DEST)
