"""Tests that two numbers for each column are computed from every row of the file.

The summary of a data file describes each column from the first 10 rows and a
simple random sample of 1000 of the others.  A treatment that 5 of 50,000 units
received is 0 in every one of those 1010 rows with probability about
(1 - 1000 / 49990)^5 = 0.90, so the sample usually shows it as constant.  The
model would then leave the analysis out, or the analyst would have to open the
file to find out.

The tool reads every row of the file anyway.  So, as Jake Bowers decided, it
also reports for each column two numbers that it computes from all the rows:

- `nunique_file`, the number of distinct values, not counting missing ones;
- `missing_pct_file`, the percent of rows with no value, to one decimal place.

`nunique_sample`, `missing_pct` and `sample_values` keep their meaning: they
describe the rows used.

Each wrong version that these tests are written against computes the two numbers
from the rows used, or from the first 1010 rows.  So every rare value and every
missing value below sits in a row that is neither among the first 1010 rows nor
among the rows used.  `rows_not_used` finds those rows by asking the tool's own
function which rows it uses.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from rows_sampled_support import N_DRAWN, N_FIRST, column, summarize, write

from reanalysis_tool.data_inventory import compact_schema_summary
from reanalysis_tool.summary_rows import rows_for_summary

N_LONG = 50_000
N_MEDIUM = 3000  # for the formats: an xlsx file of 50,000 rows takes long to write


def rows_not_used(n_rows: int) -> np.ndarray:
    """Rows after the first 1010 that the summary of a file of `n_rows` rows leaves out."""
    used = rows_for_summary(n_rows, N_FIRST, N_DRAWN)
    return np.setdiff1d(np.arange(N_FIRST + N_DRAWN, n_rows), used)


def long_study() -> pd.DataFrame:
    """50,000 made-up rows whose rare and missing values are all in rows not used.

    About 48,990 * (1 - 1000 / 49,990) = 48,010 rows are not used, enough for
    the 25,000 that `half_recorded` needs.
    """
    row = np.arange(N_LONG)
    unused = rows_not_used(N_LONG)
    treatment = np.zeros(N_LONG, dtype=int)
    treatment[unused[np.linspace(0, len(unused) - 1, 5).astype(int)]] = 1
    # 400 different incomes, each in 125 rows.  The 150 rows that lose their
    # income are 150 different rows, so each income is left in at least 124 rows.
    income = 20 + (row % 400) * 0.25
    income[unused[:150]] = np.nan
    half_recorded = np.full(N_LONG, 7.0)
    half_recorded[unused[:25_000]] = np.nan
    site = np.full(N_LONG, "north", dtype=object)
    site[unused[:12_345]] = None
    return pd.DataFrame({
        "row_id": row,                    # never missing, so no line of the csv is blank
        "treatment": treatment,           # 1 in 5 rows
        "always_zero": 0,
        "income": income,                 # missing in 150 rows: 150 / 50,000 = 0.3 percent
        "half_recorded": half_recorded,   # missing in 25,000 rows: 50.0 percent
        "site": site,                     # missing in 12,345 rows: 24.69 percent
        "never_recorded": np.nan,
    })


@pytest.fixture(scope="module")
def long_summary(tmp_path_factory) -> dict:
    """The summary of the long study, stored as csv."""
    folder = tmp_path_factory.mktemp("long")
    write(long_study(), folder / "long.csv")
    summary = summarize(folder)
    # The premise of every test below: 1010 of the 50,000 rows are used.
    assert summary["total_rows"] == N_LONG
    assert summary["rows_used"] == N_FIRST + N_DRAWN
    return summary


def test_a_treatment_that_five_rows_in_50000_received_is_not_called_constant(long_summary):
    """The substantive point.  The rows used hold only zeros, and the file holds 5 ones."""
    treatment = column(long_summary, "treatment")
    assert treatment["nunique_sample"] == 1
    assert treatment["nunique_file"] == 2
    assert type(treatment["nunique_file"]) is int


def test_a_column_with_one_value_in_all_50000_rows_has_nunique_file_1(long_summary):
    """Rule 8 tells the model that 1 means constant, so 1 must mean exactly that."""
    assert column(long_summary, "always_zero")["nunique_file"] == 1
    assert column(long_summary, "always_zero")["missing_pct_file"] == 0.0


def test_distinct_values_are_counted_in_all_rows_not_in_the_rows_used(long_summary):
    """`row_id` has 50,000 values and 1010 rows can show only 1010 of them.

    Of the 400 incomes, a sample of 1010 rows misses about
    400 * (1 - 1/400)^1010 = 32, so the rows used show fewer than 400.
    """
    assert column(long_summary, "row_id")["nunique_sample"] == N_FIRST + N_DRAWN
    assert column(long_summary, "row_id")["nunique_file"] == N_LONG
    assert column(long_summary, "income")["nunique_sample"] < 400
    assert column(long_summary, "income")["nunique_file"] == 400


def test_missing_pct_file_is_the_percent_of_all_rows_with_no_value(long_summary):
    """No row used has a missing value here, so the sampled percent is 0 for all three.

    50.0 would be 0.5 if the tool reported a fraction.  12,345 / 50,000 is
    24.69 percent, which the tool rounds to 24.7 as it rounds `missing_pct`.
    """
    for name, percent in [("income", 0.3), ("half_recorded", 50.0), ("site", 24.7)]:
        assert column(long_summary, name)["missing_pct"] == 0.0
        assert column(long_summary, name)["missing_pct_file"] == percent


def test_a_missing_value_is_not_counted_as_a_distinct_value(long_summary):
    """A column of one value and some missing ones is constant where it is recorded.

    A tool that counts "no value" as a value reports 2 for `half_recorded` and
    for `site`, and 401 for `income`.  The model would then not see that the
    column is constant.
    """
    assert column(long_summary, "half_recorded")["nunique_file"] == 1
    assert column(long_summary, "site")["nunique_file"] == 1
    assert column(long_summary, "income")["nunique_file"] == 400


def test_a_column_with_no_value_in_any_row_has_no_distinct_value(long_summary):
    never = column(long_summary, "never_recorded")
    assert never["nunique_file"] == 0
    assert type(never["nunique_file"]) is int
    assert never["missing_pct_file"] == 100.0


def test_in_a_short_file_the_whole_file_numbers_equal_the_sampled_ones(tmp_path):
    """A file of 12 rows is used whole, so both pairs of numbers describe the same rows.

    `dose` has 3 missing values in 12 rows, 25.0 percent, and the two values
    1.5 and 2.5.  `arm` has 6 missing values, 50.0 percent, and one value.
    """
    dose = [1.5, 1.5, np.nan, 2.5, 2.5, np.nan, 1.5, 2.5, np.nan, 1.5, 2.5, 1.5]
    arm = ["treated", None] * 6
    write(pd.DataFrame({"row_id": np.arange(12), "dose": dose, "arm": arm}),
          tmp_path / "short.csv")
    summary = summarize(tmp_path)
    assert summary["rows_used"] == 12
    expected = {"row_id": (12, 0.0), "dose": (2, 25.0), "arm": (1, 50.0)}
    for name, (distinct, percent) in expected.items():
        described = column(summary, name)
        assert (described["nunique_file"], described["missing_pct_file"]) == (distinct, percent)
        assert described["nunique_sample"] == described["nunique_file"]
        assert described["missing_pct"] == described["missing_pct_file"]


def medium_study() -> pd.DataFrame:
    """3000 made-up rows with a whole number, a decimal number, a text and a date.

    As in the long study, the rare value of `arm` and all missing values are in
    rows not used.  About 1990 * (1 - 1000 / 2990) = 1324 rows are not used.
    """
    row = np.arange(N_MEDIUM)
    unused = rows_not_used(N_MEDIUM)
    score = (row % 7) * 1.5
    score[unused[:303]] = np.nan
    arm = np.full(N_MEDIUM, "control", dtype=object)
    arm[unused[400:403]] = "treated"
    arm[unused[500:560]] = None
    return pd.DataFrame({
        "row_id": row,
        "score": score,   # 7 values; missing in 303 rows: 10.1 percent
        "arm": arm,       # 2 values; missing in 60 rows: 2.0 percent
        "day": pd.Timestamp("2026-01-01") + pd.to_timedelta(row % 30, unit="D"),
    })


@pytest.mark.parametrize("suffix", ["csv", "tsv", "parquet", "xlsx"])
def test_every_format_and_every_type_of_column_gets_the_same_two_numbers(tmp_path, suffix):
    """The two numbers describe the data, so the format of the file must not change them.

    A version that adds them for csv files only fails here with a missing name.
    The date column is text in a csv file and a date in a parquet or xlsx file.
    """
    if suffix == "parquet":
        pytest.importorskip("pyarrow")
    write(medium_study(), tmp_path / f"study.{suffix}")
    summary = summarize(tmp_path)
    assert summary["total_rows"] == N_MEDIUM
    assert summary["rows_used"] == N_FIRST + N_DRAWN
    # The rows used hold neither the 3 treated rows nor any missing value.
    assert column(summary, "arm")["nunique_sample"] == 1
    assert column(summary, "score")["missing_pct"] == 0.0
    expected = {"row_id": (N_MEDIUM, 0.0), "score": (7, 10.1), "arm": (2, 2.0), "day": (30, 0.0)}
    for name, (distinct, percent) in expected.items():
        described = column(summary, name)
        assert type(described["nunique_file"]) is int
        assert (described["nunique_file"], described["missing_pct_file"]) == (distinct, percent)


def test_the_two_numbers_do_not_depend_on_how_many_rows_the_caller_asks_for(tmp_path):
    """`first_rows` and `max_rows` choose the rows used.  The whole file stays the same."""
    write(medium_study(), tmp_path / "study.csv")
    summary = summarize(tmp_path, first_rows=0, max_rows=5)
    assert summary["rows_used"] == 5
    assert column(summary, "row_id")["nunique_file"] == N_MEDIUM
    assert column(summary, "arm")["nunique_file"] == 2
    assert column(summary, "score")["missing_pct_file"] == 10.1


def test_each_file_of_a_folder_gets_the_numbers_of_its_own_rows(tmp_path):
    """Two files with the same column names must not share or add up their counts.

    `wave` has 3 values in the first file and 7 in the second.  It is missing
    in 200 of 2000 rows, 10.0 percent, and in 600 of 3000 rows, 20.0 percent.
    The second file's `only_here` is not in the first.
    """
    row = np.arange(2000)
    first = pd.DataFrame({"row_id": row, "wave": np.where(row >= 1800, np.nan, row % 3)})
    row = np.arange(3000)
    second = pd.DataFrame({
        "row_id": row,
        "wave": np.where(row >= 2400, np.nan, row % 7),
        "only_here": row % 11,
    })
    write(first, tmp_path / "a_first.csv")
    write(second, tmp_path / "b_second.csv")
    both = compact_schema_summary(tmp_path)
    assert [f["filename"] for f in both["files"]] == ["a_first.csv", "b_second.csv"]
    expected = [
        {"row_id": (2000, 0.0), "wave": (3, 10.0)},
        {"row_id": (3000, 0.0), "wave": (7, 20.0), "only_here": (11, 0.0)},
    ]
    for file_summary, columns in zip(both["files"], expected, strict=True):
        assert [c["name"] for c in file_summary["columns"]] == list(columns)
        for name, (distinct, percent) in columns.items():
            described = column(file_summary, name)
            assert (described["nunique_file"], described["missing_pct_file"]) == (
                distinct, percent)
