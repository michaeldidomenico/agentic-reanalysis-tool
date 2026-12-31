"""A made-up sorted study and helpers for the tests of the rows used in the summary.

Three test files use these: one about which rows the summary is computed from,
one about wrong ways of choosing those rows, and one about what the model is told.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from reanalysis_tool.data_inventory import compact_schema_summary

N_ROWS = 4000
N_BEFORE_CHANGE = 1500  # treatment is 0 and income is missing in these rows
N_FIRST = 10            # leading rows that are always used
N_DRAWN = 1000          # rows drawn at random from the other N_ROWS - N_FIRST
N_VILLAGES = 80         # 50 consecutive rows each


def sorted_study() -> pd.DataFrame:
    """A made-up study of 4000 rows, sorted by village and so by treatment."""
    row = np.arange(N_ROWS)
    late = row >= N_BEFORE_CHANGE
    income = np.random.default_rng(20261231).normal(50, 10, N_ROWS).round(2)
    income[~late] = np.nan
    position = np.select(
        [row < N_FIRST, row < 1010, row < 3000],
        ["first 10", "rows 11 to 1010", "middle"],
        "last 1000",
    )
    return pd.DataFrame({
        "row_id": row,                               # a different value in every row
        "village": row // (N_ROWS // N_VILLAGES),
        "treatment": late.astype(int),
        "income": income,
        "position": position,
    })


def write(data: pd.DataFrame, path: Path) -> None:
    """Write `data` in the format that the name of `path` asks for."""
    if path.suffix == ".xlsx":
        data.to_excel(path, index=False)
    elif path.suffix == ".parquet":
        data.to_parquet(path, index=False)
    elif path.suffix in {".tsv", ".tab", ".txt"}:
        data.to_csv(path, sep="\t", index=False)
    else:
        data.to_csv(path, index=False)


def summarize(folder: Path, **keywords) -> dict:
    """The summary of the only file in `folder`.

    The tool skips a file that it cannot read, so the count of files is checked
    here: otherwise a failed read would look like a missing list item.
    """
    summary = compact_schema_summary(folder, **keywords)
    assert summary["n_files"] == 1
    return summary["files"][0]


def column(file_summary: dict, name: str) -> dict:
    """What the summary says about the column called `name`."""
    return next(c for c in file_summary["columns"] if c["name"] == name)


def counts(file_summary: dict, name: str) -> dict:
    """Number of rows used with each value of a column of at most 5 values."""
    return {s["value"]: s["count"] for s in column(file_summary, name)["sample_values"]}


def sd_of_count(marked: int, population: int = N_ROWS - N_FIRST, draws: int = N_DRAWN):
    """Standard deviation of the number of marked rows in a simple random sample.

    `draws` rows are drawn without replacement from `population` rows, of which
    `marked` have some property, so the count is hypergeometric.
    """
    share = marked / population
    return math.sqrt(draws * share * (1 - share) * (population - draws) / (population - 1))
