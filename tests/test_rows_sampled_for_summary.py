"""Tests of which rows of a data file the summary for the model is computed from.

Before the runs, the tool describes each column of each data file to a model: its
type, the share of rows with no value, the number of distinct values and some of
the values.  The model matches the columns to the variables of the plan.  Until
now `compact_schema_summary` computed all of this from the first 1000 rows.

Data files are often sorted, by village, by block or by treatment arm.  In a
sorted file the first 1000 rows can show a treatment column that is always 0, or
an outcome that is always missing, although both vary further down.  The model
may then conclude that an analysis in the plan cannot be done.

The design, as Jake Bowers approved it: the summary is computed from the first 10
rows plus a simple random sample of 1000 of the remaining rows, drawn without
replacement with a fixed seed.  The rows used keep their order in the file.  A
file with at most 1010 rows is used whole.  Each file's summary reports
`total_rows`, the exact number of rows in the file, and `rows_used`.

The summary reports no row numbers, so the tests below see which rows were used
only through counts.  Every column that is counted has at most 5 distinct values,
because the summary lists the counts of the 5 most frequent values and no more.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from reanalysis_tool.data_inventory import compact_schema_summary
from reanalysis_tool.spec_generator import format_schema_summary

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
    """Write `data` as csv or as xlsx, whichever the name of `path` asks for."""
    if path.suffix == ".xlsx":
        data.to_excel(path, index=False)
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


@pytest.fixture(scope="module", params=["csv", "xlsx"])
def sorted_folder(request, tmp_path_factory) -> Path:
    """A folder that holds the sorted study, once as csv and once as xlsx."""
    folder = tmp_path_factory.mktemp("raw_data")
    write(sorted_study(), folder / f"study.{request.param}")
    return folder


@pytest.fixture(scope="module")
def sorted_summary(sorted_folder) -> dict:
    """The summary of the sorted study with the default numbers of rows."""
    return summarize(sorted_folder)


def test_a_column_that_changes_after_row_1500_is_seen_to_change(sorted_summary):
    """The substantive point: the model must not be told that treatment is constant.

    From the first 1000 rows alone, treatment is always 0 and income is missing
    in every row.
    """
    assert set(counts(sorted_summary, "treatment")) == {0, 1}
    assert column(sorted_summary, "income")["missing_pct"] < 100


def test_shares_among_the_rows_used_are_near_the_shares_in_the_file(sorted_summary):
    """2500 of the 4000 rows have treatment 1 and an income.

    The first 10 rows all have treatment 0, so every 1 comes from the 1000 rows
    drawn from the other 3990, of which 2500 are 1s.  The expected number of 1s
    is 1000 * 2500 / 3990 = 626.6 and its standard deviation is
    sqrt(1000 * 0.6266 * 0.3734 * 2990 / 3989) = 13.2.  We allow 4 standard
    deviations, 53 rows or 5.2 percent of the 1010 rows used.  A simple random
    sample misses by more than that about 6 times in 100,000 seeds, and the first
    1000 rows of the file miss by 627 rows.
    """
    seen = counts(sorted_summary, "treatment")
    expected_ones = N_DRAWN * (N_ROWS - N_BEFORE_CHANGE) / (N_ROWS - N_FIRST)
    assert abs(seen.get(1, 0) - expected_ones) < 4 * sd_of_count(N_ROWS - N_BEFORE_CHANGE)
    # Income is missing exactly where treatment is 0, in the file and so in any
    # set of rows.  The summary rounds the percentage to one decimal place.
    missing_pct = column(sorted_summary, "income")["missing_pct"]
    assert missing_pct == pytest.approx(100 * seen[0] / (seen[0] + seen[1]), abs=0.06)


def test_the_first_ten_rows_are_always_among_the_rows_used(sorted_summary):
    """A person who opens the file sees its first rows, and so must the model."""
    assert counts(sorted_summary, "position")["first 10"] == N_FIRST


def test_the_summary_reports_the_rows_in_the_file_and_the_rows_used(sorted_summary):
    """A count of 627 treated rows means little unless the model knows out of how many.

    The old `total_rows` counted the lines of the file, which is wrong for xlsx.
    """
    assert sorted_summary["total_rows"] == N_ROWS
    assert sorted_summary["rows_used"] == N_FIRST + N_DRAWN


def test_the_model_is_sent_the_number_of_rows_used(sorted_summary):
    """`format_schema_summary` writes the text that the model reads."""
    sent = json.loads(format_schema_summary({"n_files": 1, "files": [sorted_summary]}))
    assert sent["files"][0]["total_rows"] == N_ROWS
    assert sent["files"][0]["rows_used"] == N_FIRST + N_DRAWN


def test_no_row_is_used_twice(sorted_summary):
    """`row_id` differs in every row, so 1010 distinct values are 1010 different rows."""
    assert column(sorted_summary, "row_id")["nunique_sample"] == N_FIRST + N_DRAWN


def test_the_rows_used_are_spread_over_the_file_not_one_block(sorted_summary):
    """Rows 11 to 1010, the last 1000, or any other run of 1000 rows would fail here.

    A run of 1000 consecutive rows touches at most 21 of the 80 villages.  A
    simple random sample of 1000 misses a given village of 50 rows with
    probability about (2990 / 3990)^50 = 5.4e-7, so about 4 seeds in 100,000
    miss any of the 79 villages that the first 10 rows do not already supply.
    Each end of the file holds 1000 of the 3990 rows drawn from, so we expect
    1000 * 1000 / 3990 = 250.6 rows from each, give or take 4 standard deviations
    of sqrt(1000 * 0.2506 * 0.7494 * 2990 / 3989) = 11.9.
    """
    assert column(sorted_summary, "village")["nunique_sample"] == N_VILLAGES
    seen = counts(sorted_summary, "position")
    for end in ("rows 11 to 1010", "last 1000"):
        assert abs(seen[end] - N_DRAWN * 1000 / (N_ROWS - N_FIRST)) < 4 * sd_of_count(1000)


def test_the_rows_used_keep_their_order_in_the_file(sorted_summary):
    """For a column of more than 20 values the summary lists the smallest value, the
    largest, and then the next three distinct values in the order of the rows used.

    Villages are numbered in file order, so rows in file order give 0, 79, 1, 2, 3.
    Rows in the order in which they were drawn would give three arbitrary villages.
    """
    assert column(sorted_summary, "village")["sample_values"] == [0, N_VILLAGES - 1, 1, 2, 3]


def test_first_rows_and_max_rows_set_the_two_numbers_of_rows(sorted_folder):
    """`first_rows` leading rows are kept and `max_rows` more are drawn."""
    summary = summarize(sorted_folder, first_rows=25, max_rows=5)
    assert summary["rows_used"] == 30
    # Rows 1 to 25 are the 10 marked "first 10" and 15 of "rows 11 to 1010".
    seen = counts(summary, "position")
    assert seen["first 10"] == 10
    assert seen["rows 11 to 1010"] >= 15
    assert column(summary, "row_id")["sample_values"][2:] == [1, 2, 3]
    # 3000 + 1000 rows are all 4000, so nothing is left to draw from.
    assert summarize(sorted_folder, first_rows=3000, max_rows=1000)["rows_used"] == N_ROWS


@pytest.mark.parametrize("n_rows", [7, 1010])
def test_a_file_of_at_most_1010_rows_is_used_whole(tmp_path, n_rows):
    """Nothing is gained by sampling a file that small, down to fewer rows than 10."""
    arm = np.where(np.arange(n_rows) < n_rows // 3, "control", "treated")
    write(pd.DataFrame({"row_id": np.arange(n_rows), "arm": arm}), tmp_path / "small.csv")
    summary = summarize(tmp_path)
    assert counts(summary, "arm") == {"control": n_rows // 3, "treated": n_rows - n_rows // 3}
    assert summary["total_rows"] == n_rows
    assert summary["rows_used"] == n_rows


def test_one_row_more_than_1010_and_a_row_is_left_out(tmp_path):
    """The other side of the boundary: 1011 rows, of which 1010 are used."""
    write(pd.DataFrame({"row_id": np.arange(1011)}), tmp_path / "boundary.csv")
    summary = summarize(tmp_path)
    assert summary["total_rows"] == 1011
    assert summary["rows_used"] == 1010
    assert column(summary, "row_id")["nunique_sample"] == 1010


def test_total_rows_counts_rows_not_lines(tmp_path):
    """A note with a line break inside it is one row on two lines of a csv file.

    12 rows, 3 of them with such a note, take 15 lines after the header.
    """
    notes = ["one line"] * 9 + ["first line\nsecond line"] * 3
    write(pd.DataFrame({"row_id": np.arange(12), "note": notes}), tmp_path / "notes.csv")
    summary = summarize(tmp_path)
    assert summary["total_rows"] == 12
    assert summary["rows_used"] == 12


def test_two_calls_give_the_same_summary(sorted_folder):
    """Two runs of the tool must send the model the same description of the data."""
    assert summarize(sorted_folder) == summarize(sorted_folder)


def test_two_python_processes_give_the_same_summary(tmp_path):
    """Two runs of the tool are two processes, and each could seed itself anew.

    Python's `hash` of a string differs between processes unless PYTHONHASHSEED
    is set, so a seed made from the hash of the file's name would pass the test
    of two calls above and fail this one.
    """
    write(sorted_study(), tmp_path / "study.csv")
    script = (
        "import json, sys\n"
        "from reanalysis_tool.data_inventory import compact_schema_summary\n"
        "print(json.dumps(compact_schema_summary(sys.argv[1]), sort_keys=True))\n"
    )
    source = Path(sys.modules[compact_schema_summary.__module__].__file__).parents[1]
    printed = []
    for hash_seed in ("1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": hash_seed, "PYTHONPATH": str(source)}
        done = subprocess.run(
            [sys.executable, "-c", script, str(tmp_path)],
            env=env, capture_output=True, text=True, check=True,
        )
        printed.append(json.loads(done.stdout))
    assert printed[0] == printed[1]
    assert printed[0] == compact_schema_summary(tmp_path)
    assert printed[0]["files"][0]["rows_used"] == N_FIRST + N_DRAWN
