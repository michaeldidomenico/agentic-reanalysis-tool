"""Tests that two numbers for each column are computed from every row of the file.

The summary of a data file describes each column from the first 10 rows and a
simple random sample of 1000 of the others.  A treatment that 5 of 50,000 units
received is 0 in every one of those 1010 rows with probability about
(1 - 1000 / 49990)^5 = 0.90, so the sample usually shows it as constant.  The
model would then leave the analysis out, or the analyst would have to open the
file to find out.

The tool reads every row of the file anyway.  So, as Jake Bowers decided, it
also reports for each column two whole numbers that it computes from all the rows:

- `nunique_file`, the number of distinct values, not counting missing ones;
- `missing_rows_file`, the number of rows in which the column is missing.

The second is a number of rows and not a percent, because a percent rounded to
one decimal place shows 2 missing rows of 50,000 as 0.0, the same as none.

`nunique_sample`, `missing_pct` and `sample_values` keep their meaning: they
describe the rows used.

Each wrong version that these tests are written against computes the two numbers
from the rows used, or from the first 1010 rows.  So in the long and the medium
study below, every rare value sits in a row that is neither among the first 1010
rows nor among the rows used.  `rows_not_used` finds those rows.  Most columns
with missing values are missing in such rows only.  `two_recorded` and
`one_or_blank` are the reverse: they have a value in such rows only, so the rows
used show them as never recorded.  `never_recorded` has no value in any row.
The short file and the two files of the last test are not built that way, and
their tests say so.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from rows_sampled_support import N_DRAWN, N_FIRST, column, summarize, write
from whole_file_support import rows_not_used, whole_file_numbers

from reanalysis_tool.data_inventory import compact_schema_summary

N_LONG = 50_000
N_MEDIUM = 3000  # for the formats: an xlsx file of 50,000 rows takes long to write



def long_study() -> pd.DataFrame:
    """50,000 made-up rows in which the rows used show no rare value.

    Every 1 of `treatment`, every missing value of `income`, `half_recorded`,
    `site` and `two_missing`, and every value of `two_recorded` and
    `one_or_blank` is in a row not used.  About
    48,990 * (1 - 1000 / 49,990) = 48,010 rows are not used, enough for the
    25,000 that `half_recorded` needs.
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
    two_missing = np.full(N_LONG, 1.0)
    two_missing[unused[[100, 200]]] = np.nan
    two_recorded = np.full(N_LONG, np.nan)
    two_recorded[unused[[100, 200]]] = 1.0
    one_or_blank = np.full(N_LONG, np.nan)
    one_or_blank[unused[:300]] = 1.0
    return pd.DataFrame({
        "row_id": row,                    # never missing, so no line of the csv is blank
        "treatment": treatment,           # 1 in 5 rows
        "always_zero": 0,
        "income": income,                 # missing in 150 rows
        "half_recorded": half_recorded,   # missing in 25,000 rows
        "site": site,                     # missing in 12,345 rows
        "two_missing": two_missing,       # missing in 2 rows
        "two_recorded": two_recorded,     # missing in 50,000 - 2 = 49,998 rows
        "one_or_blank": one_or_blank,     # 1 in 300 rows, missing in 50,000 - 300 = 49,700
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
    assert column(long_summary, "treatment")["nunique_sample"] == 1
    assert whole_file_numbers(long_summary, "treatment") == (2, 0)


def test_a_column_with_one_value_in_all_50000_rows_has_nunique_file_1_and_no_missing_row(
        long_summary):
    """Rule 8 tells the model that 1 and 0 mean the same value in every row."""
    assert whole_file_numbers(long_summary, "always_zero") == (1, 0)


def test_distinct_values_are_counted_in_all_rows_not_in_the_rows_used(long_summary):
    """`row_id` has 50,000 values and 1010 rows can show only 1010 of them.

    Of the 400 incomes, a sample of 1010 rows misses about
    400 * (1 - 1/400)^1010 = 32, so the rows used show fewer than 400.
    """
    assert column(long_summary, "row_id")["nunique_sample"] == N_FIRST + N_DRAWN
    assert whole_file_numbers(long_summary, "row_id") == (N_LONG, 0)
    assert column(long_summary, "income")["nunique_sample"] < 400
    assert whole_file_numbers(long_summary, "income")[0] == 400


def test_missing_rows_file_is_the_number_of_all_rows_with_no_value(long_summary):
    """No row used has a missing value here, so the sampled percent is 0 for all three."""
    for name, rows in [("income", 150), ("half_recorded", 25_000), ("site", 12_345)]:
        assert column(long_summary, name)["missing_pct"] == 0.0
        assert whole_file_numbers(long_summary, name)[1] == rows


def test_two_missing_rows_in_50000_are_reported_as_2_and_49998_as_49998(long_summary):
    """The reason for a number of rows.  A percent would show 0.0 and 100.0.

    2 / 50,000 is 0.004 percent and 49,998 / 50,000 is 99.996 percent.  So a
    percent to one decimal place cannot tell `two_missing` from a column with
    no missing value, nor `two_recorded` from a column with no value at all.
    """
    assert whole_file_numbers(long_summary, "two_missing") == (1, 2)
    assert whole_file_numbers(long_summary, "two_recorded") == (1, 49_998)
    # The rows used show nothing of either fact.
    assert column(long_summary, "two_missing")["missing_pct"] == 0.0
    assert column(long_summary, "two_recorded")["missing_pct"] == 100.0
    assert column(long_summary, "two_recorded")["nunique_sample"] == 0


def test_a_treatment_recorded_as_1_or_left_blank_has_one_value_and_missing_rows(long_summary):
    """Rule 8 tells the model that it does not know the value of the blank rows of such a column.

    Unless the plan or a file that describes the data says that an empty cell
    records a second value, the model treats the column as it treats
    `always_zero`, and writes both numbers in its reason.  The two columns
    differ only in the number of rows with no value: 50,000 - 300 = 49,700
    here, and 0 there.
    """
    assert whole_file_numbers(long_summary, "one_or_blank") == (1, 49_700)


def test_a_missing_value_is_not_counted_as_a_distinct_value(long_summary):
    """A tool that counts "no value" as a value reports 2 for these and 401 for `income`.

    The model could then not tell a column of one value and blanks from a
    column of two values.
    """
    assert whole_file_numbers(long_summary, "half_recorded")[0] == 1
    assert whole_file_numbers(long_summary, "site")[0] == 1
    assert whole_file_numbers(long_summary, "income")[0] == 400


def test_a_column_with_no_value_in_any_row_has_no_distinct_value(long_summary):
    assert whole_file_numbers(long_summary, "never_recorded") == (0, N_LONG)


def test_in_a_short_file_the_whole_file_numbers_describe_the_rows_used(tmp_path):
    """A file of 12 rows is used whole, so both sets of numbers describe the same rows.

    `dose` has the two values 1.5 and 2.5 and is missing in 3 of 12 rows, which
    is 25.0 percent.  `arm` has one value and is missing in 6 rows, 50.0 percent.
    """
    dose = [1.5, 1.5, np.nan, 2.5, 2.5, np.nan, 1.5, 2.5, np.nan, 1.5, 2.5, 1.5]
    arm = ["treated", None] * 6
    write(pd.DataFrame({"row_id": np.arange(12), "dose": dose, "arm": arm}),
          tmp_path / "short.csv")
    summary = summarize(tmp_path)
    assert summary["rows_used"] == 12
    expected = {"row_id": (12, 0, 0.0), "dose": (2, 3, 25.0), "arm": (1, 6, 50.0)}
    for name, (distinct, rows, percent) in expected.items():
        assert whole_file_numbers(summary, name) == (distinct, rows)
        assert column(summary, name)["nunique_sample"] == distinct
        assert column(summary, name)["missing_pct"] == percent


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
        "score": score,   # 7 values; missing in 303 rows
        "arm": arm,       # 2 values; missing in 60 rows
        "day": pd.Timestamp("2026-01-01") + pd.to_timedelta(row % 30, unit="D"),
    })


# The tool accepts files with these endings.  It reads .tab and .txt as it reads .tsv.
NO_XLS = "pandas has no writer for .xls files, and this environment has no reader (xlrd)"
NO_DELTA = "the tool lists .delta among its formats and has no reader for it, nor has pandas"
ENDINGS = ["csv", "tsv", "tab", "txt", "parquet", "xlsx",
           pytest.param("xls", marks=pytest.mark.skip(reason=NO_XLS)),
           pytest.param("delta", marks=pytest.mark.skip(reason=NO_DELTA))]


@pytest.mark.parametrize("suffix", ENDINGS)
def test_a_file_of_each_format_that_can_be_written_gets_the_same_two_numbers(tmp_path, suffix):
    """The two numbers describe the data, so the format of the file must not change them.

    A version that adds them for csv files only fails here with a missing name.
    The date column is text in a csv file and a date in a parquet or xlsx file.
    The types that csv cannot hold are in test_whole_file_counts_every_kind.py.
    """
    if suffix == "parquet":
        pytest.importorskip("pyarrow")
    if suffix == "xlsx":
        pytest.importorskip("openpyxl")
    write(medium_study(), tmp_path / f"study.{suffix}")
    summary = summarize(tmp_path)
    assert summary["total_rows"] == N_MEDIUM
    assert summary["rows_used"] == N_FIRST + N_DRAWN
    # The rows used hold neither the 3 treated rows nor any missing value.
    assert column(summary, "arm")["nunique_sample"] == 1
    assert column(summary, "score")["missing_pct"] == 0.0
    expected = {"row_id": (N_MEDIUM, 0), "score": (7, 303), "arm": (2, 60), "day": (30, 0)}
    for name, numbers in expected.items():
        assert whole_file_numbers(summary, name) == numbers


def test_the_two_numbers_do_not_depend_on_how_many_rows_the_caller_asks_for(tmp_path):
    """`first_rows` and `max_rows` choose the rows used.  The whole file stays the same."""
    write(medium_study(), tmp_path / "study.csv")
    summary = summarize(tmp_path, first_rows=0, max_rows=5)
    assert summary["rows_used"] == 5
    assert whole_file_numbers(summary, "row_id") == (N_MEDIUM, 0)
    assert whole_file_numbers(summary, "arm") == (2, 60)
    assert whole_file_numbers(summary, "score") == (7, 303)


def test_each_file_of_a_folder_gets_the_numbers_of_its_own_rows(tmp_path):
    """Two files with the same column names must not share or add up their counts.

    `wave` has 3 values in the first file and 7 in the second.  It is missing
    in the last 200 of 2000 rows and in the last 600 of 3000 rows.  The second
    file's `only_here` is not in the first.  Some of those rows are among the
    rows used: this test is about keeping the files apart.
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
        {"row_id": (2000, 0), "wave": (3, 200)},
        {"row_id": (3000, 0), "wave": (7, 600), "only_here": (11, 0)},
    ]
    for file_summary, columns in zip(both["files"], expected, strict=True):
        assert [c["name"] for c in file_summary["columns"]] == list(columns)
        for name, numbers in columns.items():
            assert whole_file_numbers(file_summary, name) == numbers
