"""Tests that every column of every file is counted in every row, as the file holds it.

Jake Bowers decided that the tool computes `nunique_file` and
`missing_rows_file` for every column of every type, in every file, however many
columns, files or rows there are.  The tool does not stop counting at some
limit, and it does not fall back on the number from the rows used.  It counts
the values as pandas reads them: it does not round numbers, strip or lowercase
text, or call blank text missing.  A row with no value in any column is a row.

Each test names the wrong version that it was written against.  Reviewer T
wrote most of them, against 32 wrong versions of the tool.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from rows_sampled_support import column, summarize, write
from whole_file_support import rows_not_used, whole_file_numbers

from reanalysis_tool.data_inventory import compact_schema_summary

N_HUGE = 120_000



def typed_study() -> pd.DataFrame:
    """3000 rows with a true/false column, a category column and a date column.

    The one True, the one "treated" and the one later date are in rows not
    used, and so are the 300 rows with no date.  The category "never_assigned"
    is declared and is in no row.
    """
    n = 3000
    unused = rows_not_used(n)
    flag = np.zeros(n, dtype=bool)
    flag[unused[5]] = True
    arm = np.full(n, "control", dtype=object)
    arm[unused[6]] = "treated"
    day = pd.Series(pd.Timestamp("2026-01-01"), index=range(n))
    day[unused[7]] = pd.Timestamp("2026-06-30")
    day[unused[100:400]] = pd.NaT
    return pd.DataFrame({
        "row_id": np.arange(n),
        "flag": flag,
        "arm": pd.Categorical(arm, categories=["control", "treated", "never_assigned"]),
        "day": day,
    })


def test_true_false_category_and_date_columns_are_counted_in_every_row(tmp_path):
    """Against versions that count these types in the rows used, or count declared categories.

    A parquet file keeps the three types.  A category that is declared and is
    in no row is not a value of the column: `arm` has 2 values, not 3.
    """
    pytest.importorskip("pyarrow")
    write(typed_study(), tmp_path / "typed.parquet")
    summary = summarize(tmp_path)
    types = {c["name"]: c["dtype"] for c in summary["columns"]}
    assert (types["flag"], types["arm"]) == ("bool", "category")
    assert types["day"].startswith("datetime64")
    for name in ("flag", "arm", "day"):
        assert column(summary, name)["nunique_sample"] == 1, name
    assert column(summary, "day")["missing_pct"] == 0.0
    assert whole_file_numbers(summary, "flag") == (2, 0)
    assert whole_file_numbers(summary, "arm") == (2, 0)
    assert whole_file_numbers(summary, "day") == (2, 300)


def test_a_true_false_column_of_a_csv_file_is_counted_in_every_row(tmp_path):
    """The same for csv, so that less is lost where the test above is skipped for no pyarrow."""
    write(typed_study()[["row_id", "flag"]], tmp_path / "typed.csv")
    summary = summarize(tmp_path)
    assert column(summary, "flag")["nunique_sample"] == 1
    assert whole_file_numbers(summary, "flag") == (2, 0)


def test_the_sixtieth_column_is_counted_like_the_first(tmp_path):
    """Against a version that counts in every row for the first 50 columns only.

    Column k is 1 in one unused row and missing in k + 1 others, so a version
    that gives every column the numbers of the first also fails.  About
    990 * (1 - 1000 / 1990) = 492 of the 2000 rows are not used, and the last
    column needs 160 of them.
    """
    n = 2000
    unused = rows_not_used(n)
    assert len(unused) >= 160
    data = {}
    for k in range(60):
        values = np.zeros(n)
        values[unused[k]] = 1
        values[unused[100:101 + k]] = np.nan
        data[f"x{k:02d}"] = values
    write(pd.DataFrame(data), tmp_path / "wide.csv")
    summary = summarize(tmp_path)
    assert [c["name"] for c in summary["columns"]] == list(data)
    for k, described in enumerate(summary["columns"]):
        assert described["nunique_sample"] == 1, described["name"]
        assert described["missing_pct"] == 0.0, described["name"]
        assert whole_file_numbers(summary, described["name"]) == (2, k + 1)


def test_the_third_and_fourth_file_of_a_folder_are_counted_in_every_row(tmp_path):
    """Against a version that stops after two files."""
    n = 1500
    unused = rows_not_used(n)
    names = ["a.csv", "b.csv", "c.csv", "d.csv"]
    for k, name in enumerate(names):
        rare = np.zeros(n)
        rare[unused[k]] = 1
        rare[unused[100:101 + k]] = np.nan
        write(pd.DataFrame({"row_id": np.arange(n), "rare": rare}), tmp_path / name)
    files = compact_schema_summary(tmp_path)["files"]
    assert [f["filename"] for f in files] == names
    for k, file_summary in enumerate(files):
        assert column(file_summary, "rare")["nunique_sample"] == 1, file_summary["filename"]
        assert whole_file_numbers(file_summary, "rare") == (2, k + 1)


@pytest.fixture(scope="module")
def huge_summary(tmp_path_factory) -> dict:
    """The summary of a file of 120,000 rows.

    `late` is 1 in one unused row after row 100,000.  `tail_missing` has no
    value in the last 6000 rows, and a version that reads only the first
    100,000 rows sees none of them.
    """
    row = np.arange(N_HUGE)
    unused = rows_not_used(N_HUGE)
    late = np.zeros(N_HUGE, dtype=int)
    late[unused[unused > 100_000][0]] = 1
    tail_missing = np.where(row >= N_HUGE - 6000, np.nan, 3.0)
    folder = tmp_path_factory.mktemp("huge")
    write(pd.DataFrame({"row_id": row, "late": late, "tail_missing": tail_missing}),
          folder / "huge.csv")
    return summarize(folder)


def test_no_limit_of_100000_on_the_rows_read_or_on_the_number_counted(huge_summary):
    """Against a version that counts in the first 100,000 rows, or stops counting at 100,000.

    No test of a finite file rules out every limit.  This one rules out
    limits up to 120,000 rows and 120,000 distinct values.
    """
    assert huge_summary["total_rows"] == N_HUGE
    assert whole_file_numbers(huge_summary, "row_id") == (N_HUGE, 0)
    assert column(huge_summary, "late")["nunique_sample"] == 1
    assert whole_file_numbers(huge_summary, "late") == (2, 0)
    assert whole_file_numbers(huge_summary, "tail_missing") == (1, 6000)


def test_a_row_with_no_value_in_any_column_is_still_a_row_of_the_file(tmp_path):
    """Against a version that drops wholly empty rows before it counts.

    4 of the 8 rows have no value in either column, so each column is missing
    in 4 rows.  With the empty rows dropped the tool would report 0.
    """
    half = [1.0, np.nan] * 4
    write(pd.DataFrame({"a": half, "b": half}), tmp_path / "gaps.csv")
    summary = summarize(tmp_path)
    assert summary["total_rows"] == 8
    for name in ("a", "b"):
        assert whole_file_numbers(summary, name) == (1, 4)


def test_rows_that_repeat_one_another_are_all_counted(tmp_path):
    """Against a version that drops repeated rows first.

    The file has no identifier: 9 rows of (0, missing) and 1 row of (1, 2.0).
    `y` is missing in 9 rows.  Without the repeats it would be missing in 1.
    """
    write(pd.DataFrame({"z": [0] * 9 + [1], "y": [np.nan] * 9 + [2.0]}), tmp_path / "rep.csv")
    summary = summarize(tmp_path)
    assert whole_file_numbers(summary, "y") == (1, 9)
    assert whole_file_numbers(summary, "z") == (2, 0)


def test_numbers_that_differ_in_any_decimal_place_are_different_values(tmp_path):
    """Against a version that rounds numbers before counting.

    `dose` has the 3 values 0.001, 0.002 and 0.004.  `near_one` has the 2
    values 1.0 and 1.00001, which rounding to four places makes one.
    """
    write(pd.DataFrame({"row_id": np.arange(4), "dose": [0.001, 0.002, 0.004, 0.004],
                        "near_one": [1.0, 1.00001, 1.0, 1.00001]}), tmp_path / "dose.csv")
    summary = summarize(tmp_path)
    assert whole_file_numbers(summary, "dose") == (3, 0)
    assert whole_file_numbers(summary, "near_one") == (2, 0)


def test_text_is_counted_as_written_and_blank_text_is_a_value(tmp_path):
    """Against versions that strip or lowercase text, or call blank text missing.

    In a parquet file "treated", "Treated" and "treated " are three values, and
    "" and "  " are two more.  Only the one row with no text is missing.
    """
    pytest.importorskip("pyarrow")
    arm = ["treated", "Treated", "treated ", "", "  ", None]
    write(pd.DataFrame({"row_id": np.arange(6), "arm": arm}), tmp_path / "text.parquet")
    assert whole_file_numbers(summarize(tmp_path), "arm") == (5, 1)


def test_missing_is_what_pandas_reports_after_it_has_read_the_file(tmp_path):
    """Against a rule of the tool's own for blank text.

    pandas reads "" and "NA" in a csv file as missing.  In a parquet file both
    are text.  So the same table has the 2 values "x" and "y" and 2 missing
    rows as csv, and 4 values and no missing row as parquet.
    """
    pytest.importorskip("pyarrow")
    table = pd.DataFrame({"row_id": np.arange(5), "code": ["", "NA", "x", "y", "x"]})
    for suffix in ("csv", "parquet"):
        (tmp_path / suffix).mkdir()
        write(table, tmp_path / suffix / f"t.{suffix}")
    assert whole_file_numbers(summarize(tmp_path / "csv"), "code") == (2, 2)
    assert whole_file_numbers(summarize(tmp_path / "parquet"), "code") == (4, 0)


def test_the_number_1_and_the_text_1_in_one_column_stay_two_values(tmp_path):
    """Against a version that turns every value into text before counting.

    A sheet holds the number 1, the text "1", the text "x" and the number 2 in
    one column.  pandas keeps all four apart.  As text, 1 and "1" are one value.
    """
    pytest.importorskip("openpyxl")
    write(pd.DataFrame({"row_id": np.arange(4), "mixed": [1, "1", "x", 2]}), tmp_path / "m.xlsx")
    assert whole_file_numbers(summarize(tmp_path), "mixed") == (4, 0)
