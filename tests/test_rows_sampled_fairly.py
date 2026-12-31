"""Tests that the rows used in the summary are a simple random sample, one per file.

The tests in test_rows_sampled_for_summary.py state the design: the summary of a
data file is computed from its first 10 rows plus 1000 of the other rows, drawn
without replacement.  Two reviewers wrote wrong versions of the tool that pass
those tests.  Each test here names the wrong version that it catches:

- only csv and xlsx files are sampled, and the other formats keep the first 1000 rows;
- every k-th row is taken, with no random draw;
- the rows are drawn with unequal chances, or in pairs of neighbours, or one from
  each of 1000 equal runs of rows;
- the seed depends on the file's name, its folder or its date;
- one random number generator serves all the files of a folder;
- lines of a csv file are chosen before the file is parsed into rows;
- a file is used whole when it has at most 1010 rows, whatever the caller asked for;
- a zero for `first_rows` or `max_rows` is read as "not given".
"""
from __future__ import annotations

import os
import shutil

import numpy as np
import pandas as pd
import pytest
from rows_sampled_support import (
    N_DRAWN,
    N_FIRST,
    N_ROWS,
    column,
    counts,
    sd_of_count,
    sorted_study,
    summarize,
    write,
)

from reanalysis_tool.data_inventory import compact_schema_summary


@pytest.mark.parametrize("suffix", ["tsv", "tab", "txt", "parquet"])
def test_every_format_is_sampled_and_gets_the_same_rows_as_csv(tmp_path, suffix):
    """A version that samples csv and xlsx only would leave treatment constant here.

    The rows are chosen by their position in the file and by nothing else, so the
    same study in two formats must give the same counts.
    """
    if suffix == "parquet":
        pytest.importorskip("pyarrow")
    for name in ("csv", suffix):
        (tmp_path / name).mkdir()
        write(sorted_study(), tmp_path / name / f"study.{name}")
    summary = summarize(tmp_path / suffix)
    assert set(counts(summary, "treatment")) == {0, 1}
    assert summary["total_rows"] == N_ROWS
    assert summary["rows_used"] == N_FIRST + N_DRAWN
    as_csv = summarize(tmp_path / "csv")
    for name in ("treatment", "position"):
        assert counts(summary, name) == counts(as_csv, name)


def test_a_column_that_alternates_is_not_seen_as_constant(tmp_path):
    """Every second row of a file shows a column that alternates as constant.

    `wave` is 0 in the first 10 rows and then 0, 1, 0, 1, ... in the other 2000.
    A tool that takes every second of those 2000 rows reports 0 ones or 1000.
    A simple random sample of 1000 of the 2000 rows, of which 1000 are ones,
    holds 1000 * 1000 / 2000 = 500 ones on average, with standard deviation
    sqrt(1000 * 0.5 * 0.5 * 1000 / 1999) = 11.2.  We allow 4 standard deviations,
    45 rows.  The seed is fixed, so the chance of 6 in 100,000 that a simple
    random sample misses by more was taken once, when the seed was chosen.
    """
    row = np.arange(2010)
    wave = np.where(row < N_FIRST, 0, row % 2)
    write(pd.DataFrame({"wave": wave}), tmp_path / "waves.csv")
    summary = summarize(tmp_path)
    # Without this the test would pass for a tool that reads the first 1000 rows,
    # which hold 495 ones.
    assert summary["rows_used"] == N_FIRST + N_DRAWN
    seen = counts(summary, "wave")
    assert set(seen) == {0, 1}
    assert abs(seen[1] - 500) < 4 * sd_of_count(1000, population=2000)


def test_over_200_seeds_the_count_has_the_mean_and_spread_of_a_simple_random_sample(
        tmp_path, monkeypatch):
    """One seed cannot show that rows have equal chances and are drawn one by one.

    The file has 400 rows, sorted so that `half` is "late" from row 201 on.  The
    first 10 rows are kept and 100 of the other 390 are drawn.  200 of those 390
    are late, so the number of late rows among the 100 is hypergeometric:

        mean  100 * 200 / 390                                   = 51.28
        sd    sqrt(100 * (200/390) * (190/390) * 290 / 389)     =  4.32

    We draw with seeds 0 to 199 and compute the mean and the standard deviation
    of the 200 counts.

    The mean of 200 counts has standard error 4.32 / sqrt(200) = 0.31, and we
    allow 4 of those, 1.22 rows.  Late rows that are 1.2 times as likely to be
    drawn as early rows give a mean near 100 * 240 / 430 = 55.8, which is 4.5
    rows off.

    The standard deviation of 200 counts that are close to normal has standard
    error of about 4.32 / sqrt(2 * 199) = 0.05 * 4.32, and we allow 4 of those,
    so the computed value must lie between 0.8 * 4.32 and 1.2 * 4.32.  Rows
    drawn as 50 pairs of neighbours give counts with twice the variance, a
    standard deviation of 1.41 * 4.32.  One row from each of 100 equal runs of
    rows gives a standard deviation below 1, because only the run that contains
    row 201 can add to the count by chance.

    Both tolerances are 4 standard errors, so a correct tool fails each with
    probability about 6 in 100,000.  The 200 seeds are fixed, so that chance was
    taken once, when this test was written.
    """
    row = np.arange(400)
    half = np.where(row >= 200, "late", "early")
    write(pd.DataFrame({"row_id": row, "half": half}), tmp_path / "small.csv")
    late = []
    for seed in range(200):
        # The name is given as text so that this file can be read before the
        # module exists.  The tool must look the seed up each time it draws.
        monkeypatch.setattr("reanalysis_tool.summary_rows.SAMPLE_SEED", seed)
        summary = summarize(tmp_path, first_rows=10, max_rows=100)
        assert summary["rows_used"] == 110
        late.append(counts(summary, "half")["late"])
    sd = sd_of_count(200, population=390, draws=100)
    assert sd == pytest.approx(4.32, abs=0.005)
    assert abs(np.mean(late) - 100 * 200 / 390) < 4 * sd / np.sqrt(200)
    assert 0.8 * sd < np.std(late, ddof=1) < 1.2 * sd


def test_a_copy_under_another_name_folder_and_date_gets_the_same_rows(tmp_path):
    """A coauthor's copy of the data must give the summary that mine gives.

    A seed made from the file's name, its path or the time it was last changed
    would draw other rows from the copy.  Only the `filename` field may differ.
    """
    (tmp_path / "mine").mkdir()
    (tmp_path / "theirs" / "deeper").mkdir(parents=True)
    write(sorted_study(), tmp_path / "mine" / "study.csv")
    copy = tmp_path / "theirs" / "deeper" / "study_v2.csv"
    shutil.copy(tmp_path / "mine" / "study.csv", copy)
    os.utime(copy, (1_000_000_000, 1_000_000_000))  # last changed in September 2001
    mine = summarize(tmp_path / "mine")
    theirs = summarize(copy.parent)
    # Without this the test would pass for a tool that reads the first 1000 rows.
    assert mine["rows_used"] == N_FIRST + N_DRAWN
    assert theirs.pop("filename") == "study_v2.csv"
    assert mine.pop("filename") == "study.csv"
    assert mine == theirs


def test_a_file_is_summarized_the_same_whatever_else_is_in_the_folder(tmp_path):
    """One generator for the whole folder makes a file's rows depend on its neighbours.

    The tool reads the files of a folder in the order of their names.  The file
    `a_first.csv` is read before `study.csv` and has more than 1010 rows, so a
    shared generator has already drawn from it when it comes to `study.csv`.
    """
    (tmp_path / "alone").mkdir()
    (tmp_path / "two").mkdir()
    write(sorted_study(), tmp_path / "alone" / "study.csv")
    write(sorted_study(), tmp_path / "two" / "study.csv")
    write(sorted_study().iloc[:3000], tmp_path / "two" / "a_first.csv")
    both = compact_schema_summary(tmp_path / "two")
    assert both["n_files"] == 2
    assert [f["filename"] for f in both["files"]] == ["a_first.csv", "study.csv"]
    assert both["files"][1]["rows_used"] == N_FIRST + N_DRAWN
    assert both["files"][1] == summarize(tmp_path / "alone")


def test_line_breaks_inside_values_do_not_move_rows_in_a_long_file(tmp_path):
    """Rows are chosen after the file is parsed, not lines before.

    Every fourth of the 2000 rows has a note with a line break in it, so the
    file has 2500 lines after the header.  A tool that draws lines counts 2500
    rows and cuts some of those notes in two.
    """
    n = 2000
    notes = np.where(np.arange(n) % 4 == 0, "first line\nsecond line", "one line")
    data = pd.DataFrame({"row_id": np.arange(n), "note": notes, "arm": np.arange(n) % 2})
    write(data, tmp_path / "notes.csv")
    summary = summarize(tmp_path)
    assert summary["total_rows"] == n
    assert summary["rows_used"] == N_FIRST + N_DRAWN
    assert column(summary, "row_id")["nunique_sample"] == N_FIRST + N_DRAWN
    assert set(counts(summary, "note")) == {"first line\nsecond line", "one line"}
    assert set(counts(summary, "arm")) == {0, 1}


def test_a_short_file_is_sampled_when_the_caller_asks_for_fewer_rows(tmp_path):
    """A file is used whole when it has at most first_rows + max_rows rows.

    1010 is that sum for the default numbers only.  With 5 and 5 it is 10, so a
    file of 500 rows is sampled, and a file of 10 rows is used whole.
    """
    write(pd.DataFrame({"row_id": np.arange(500)}), tmp_path / "short.csv")
    summary = summarize(tmp_path, first_rows=5, max_rows=5)
    assert summary["total_rows"] == 500
    assert summary["rows_used"] == 10
    write(pd.DataFrame({"row_id": np.arange(10)}), tmp_path / "short.csv")
    assert summarize(tmp_path, first_rows=5, max_rows=5)["rows_used"] == 10


def test_zero_first_rows_and_zero_drawn_rows_are_honoured(tmp_path):
    """`first_rows or 10` would read a zero as "not given"."""
    write(sorted_study(), tmp_path / "study.csv")
    assert summarize(tmp_path, first_rows=0, max_rows=5)["rows_used"] == 5
    # With nothing drawn, only the first 10 rows are left, and they are all 0.
    only_first = summarize(tmp_path, max_rows=0)
    assert only_first["rows_used"] == N_FIRST
    assert only_first["total_rows"] == N_ROWS
    assert counts(only_first, "treatment") == {0: N_FIRST}
