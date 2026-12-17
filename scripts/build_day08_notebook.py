"""Bundle the validation comparison for an offline, private Kaggle GPU run."""

import argparse
import json
from textwrap import dedent

from scripts.build_day02_notebook import ROOT, cell


DEST = ROOT / "artifacts" / "kaggle" / "day08"
FILES = (
    "config.toml", "src/__init__.py", "src/protocol.py", "src/day02.py",
    "src/metrics.py", "src/baselines.py", "src/gpu_metrics.py", "src/day08.py",
)


def build(owner, dest=DEST):
    build_validation(owner, dest, "08", FILES, """# H&M · Popularity and purchase history
Rank from pre-cutoff transactions, then score only the three validation weeks.
CUDA independently recomputes AP, hit and recall for every buyer and method.
Keep the inputs private. The output contains aggregate scores only.
""")


def build_validation(owner, dest, day, files, intro, *, show=None, with_candidates=False,
                     with_ranker=False, with_comparison=False):
    sources = {"02": "development/transactions.parquet", "04": "weekly_items.parquet"}
    if with_candidates or with_ranker or with_comparison:
        sources["12"] = "candidate_audit.json"
    if with_ranker or with_comparison:
        sources["13"] = "ranker.txt"
    if with_comparison:
        sources["14"] = "validation_comparison.json"
    build_private(owner, dest, day, files, intro, sources, f"day{day}", show=show)


def build_private(owner, dest, day, files, intro, sources, module, *, show=None, verbatim=False):
    """Attach only the declared notebooks, in the order expected by prepare()."""
    cells = [
        cell("intro", intro, "markdown"),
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

            package = tempfile.TemporaryDirectory()
            os.chdir(package.name)
            sys.path.insert(0, package.name)
            Path("src").mkdir()
            Path("sql").mkdir()
        """)),
    ]
    for filename in files:
        source = (ROOT / filename).read_text(encoding="utf-8")
        name = filename.replace("/", "-").replace(".", "-")
        if verbatim:
            # Preserve the exact text checked by the Day 16 hashes, including final newlines.
            body = (f"file = Path({filename!r})\nfile.parent.mkdir(parents=True, exist_ok=True)\n"
                    f"file.write_text({source!r}, encoding='utf-8')")
        else:
            body = f"%%writefile {filename}\n{source}"
        cells.append(cell(name, body))
    variables = []
    for number, filename in sources.items():
        variable = "day" + number.replace("-", "_")
        variables.append(variable)
        cells.append(cell(f"input-{number}", f'{variable} = upstream("{number}", "{filename}")'))
    inputs = ", ".join(variables)
    run = dedent(f"""
        from src.{module} import prepare
        report = prepare({inputs}, Path("/kaggle/working/hm_day{day}"), verify_gpu=True)
    """)
    summary = show or dedent("""
        print(report["weekly_mean"])
        for week in report["weeks"]:
            print(week["week_start"], week["gpu_check"])
    """).strip()
    cells.append(cell("compare", run + summary))
    notebook = {
        "nbformat": 4, "nbformat_minor": 5, "cells": cells,
        "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}},
    }
    metadata = {
        "id": f"{owner}/hm-personalization-day-{day}", "title": f"HM Personalization Day {day}",
        "code_file": f"day{day}.ipynb", "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": True, "enable_internet": False,
        "competition_sources": [], "dataset_sources": [],
        "kernel_sources": [f"{owner}/hm-personalization-day-{d}" for d in sources],
    }
    dest.mkdir(parents=True, exist_ok=True)
    for name, data in ((metadata["code_file"], notebook), ("kernel-metadata.json", metadata)):
        (dest / name).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", required=True, help="Kaggle username for Days 2 and 4")
    build(parser.parse_args().owner)
    print(DEST)
