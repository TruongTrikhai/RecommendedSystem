"""Bundle the private computation for the public customer behavior notebook."""

import argparse
import json
from textwrap import dedent

from scripts.build_day02_notebook import ROOT, cell


DEST = ROOT / "artifacts" / "kaggle" / "day06"


def build(owner, dest=DEST):
    cells = [
        cell("intro", """# H&M · How large is the purchase rate gap?
Resample whole shoppers across the four training weeks. Each sample preserves
the shopper's changes in recency group. Only aggregate results leave this run.
""", "markdown"),
        cell("setup", dedent("""
            import os
            import sys
            import tempfile
            from pathlib import Path
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError("Enable the GPU accelerator")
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
                raise FileNotFoundError(f"Attach the private Day {day} notebook")

            day04 = upstream("04", "weekly_outcomes.parquet")
            day05 = upstream("05", "segments_audit.json")
            package = tempfile.TemporaryDirectory()
            os.chdir(package.name)
            sys.path.insert(0, package.name)
            Path("src").mkdir()
        """)),
    ]
    for filename in ("config.toml", "src/__init__.py", "src/protocol.py", "src/day06.py"):
        text = (ROOT / filename).read_text(encoding="utf-8")
        cells.append(cell(filename.replace("/", "-").replace(".", "-"),
                          f"%%writefile {filename}\n{text}"))
    cells.append(cell("compute", dedent("""
        from src.day06 import prepare, training_counts
        summary = prepare(day04, day05, Path("/kaggle/working/hm_day06"))
        print(summary["bootstrap"])
        for r in training_counts(summary["counts"]):
            print(r["segment"], r["eligible"], r["buyers"], f'{r["purchase_rate"]:.2%}')
    """)))
    notebook = {
        "nbformat": 4, "nbformat_minor": 5, "cells": cells,
        "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}},
    }
    metadata = {
        "id": f"{owner}/hm-personalization-day-06", "title": "HM Personalization Day 06",
        "code_file": "day06.ipynb", "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": True, "enable_internet": False,
        "competition_sources": [], "dataset_sources": [],
        "kernel_sources": [f"{owner}/hm-personalization-day-{d}" for d in ("04", "05")],
    }
    dest.mkdir(parents=True, exist_ok=True)
    for name, data in (("day06.ipynb", notebook), ("kernel-metadata.json", metadata)):
        (dest / name).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", required=True, help="Kaggle username for Days 4–6")
    build(parser.parse_args().owner)
    print(DEST)
