"""Tests that the text for the model repeats the two whole-file numbers of every column.

`compact_schema_summary` computes `nunique_file` and `missing_rows_file` from
every row of a data file.  `format_schema_summary` writes the text that the
model reads.  Jake Bowers decided that it passes both numbers on unchanged, as
whole numbers, for every file and every column, and adds no other name.

The summaries here are made up, so that no rule of arithmetic gives their
numbers: a version that works a number out again sends a different one.
test_rows_used_sent_to_model.py checks the request that the tool really sends.
"""
from __future__ import annotations

from whole_file_support import made_up_column, made_up_file, sent_files

NUMBERS = ("nunique_file", "missing_rows_file", "nunique_sample", "missing_pct")
COLUMN_KEYS = {"name", "dtype", "sample_values", *NUMBERS}
FILE_KEYS = {"filename", "format", "total_rows", "rows_used", "columns"}


def test_the_text_for_the_model_repeats_the_rows_in_the_file_and_the_rows_used():
    """No rule gives 123 rows used out of 2,000,000.

    A version that computes min(total_rows, 1010), or that counts anything
    itself, fails here.
    """
    sent = sent_files([made_up_file("made_up.csv", [made_up_column("treat", 0)])])[0]
    assert (sent["total_rows"], sent["rows_used"]) == (2_000_000, 123)
    assert set(sent) == FILE_KEYS


def test_the_text_for_the_model_repeats_the_whole_file_numbers_of_each_column():
    """The zeros are there for a version that takes 0 for "not given".

    Such a version puts the sampled number, or nothing, in place of a 0.  A
    column with 0 distinct values in the file beside 2 in the rows used cannot
    come from a file, so a version that works the number out also fails.
    """
    made_up = [
        {"name": "treat", "dtype": "int64", "missing_pct": 0.0, "nunique_sample": 2,
         "missing_rows_file": 4321, "nunique_file": 0,
         "sample_values": [{"value": 0, "count": 100}, {"value": 1, "count": 23}]},
        {"name": "income", "dtype": "float64", "missing_pct": 40.0, "nunique_sample": 5,
         "missing_rows_file": 0, "nunique_file": 4321,
         "sample_values": [1.5, 9.5, 2.5, 3.5, 4.5]},
    ]
    sent = sent_files([made_up_file("made_up.csv", made_up)])[0]["columns"]
    assert [c["name"] for c in sent] == ["treat", "income"]
    for told, given in zip(sent, made_up, strict=True):
        for name in NUMBERS:
            assert told[name] == given[name]
            assert type(told[name]) is type(given[name])


def test_every_file_and_every_column_keeps_its_own_whole_file_numbers():
    """Against versions that send them for the first file only, or for the first 40 columns.

    Three files have 60, 1 and 2 columns, and every column has its own numbers.
    """
    files = [
        made_up_file("a.csv", [made_up_column(f"x{k}", k) for k in range(60)]),
        made_up_file("b.csv", [made_up_column("x0", 100)]),
        made_up_file("c.csv", [made_up_column("x0", 200), made_up_column("x1", 300)]),
    ]
    for told_file, given_file in zip(sent_files(files), files, strict=True):
        for told, given in zip(told_file["columns"], given_file["columns"], strict=True):
            for name in ("name", *NUMBERS):
                assert told[name] == given[name]


def test_the_whole_file_numbers_are_sent_as_whole_numbers_not_as_text():
    """Against a version that writes 1,448,832 with commas, or 49998 as 49998.0.

    The model reads the text.  "1,448,832" in quotation marks is a name there,
    not a number, and 49998.0 reads as a measurement, not as a count of rows.
    """
    told = sent_files([made_up_file("a.csv", [made_up_column("x", 0)])])[0]["columns"][0]
    assert (told["nunique_file"], told["missing_rows_file"]) == (1_448_832, 49_998)
    assert type(told["nunique_file"]) is int
    assert type(told["missing_rows_file"]) is int


def test_whole_file_numbers_equal_to_the_sampled_ones_are_still_sent():
    """Against a version that leaves them out when they repeat what the sample shows.

    A model that finds no "nunique_file" for a column has only the sample to
    judge from.  Here no row is missing, in the file or in the rows used.
    """
    same = {"name": "m1", "dtype": "int64", "missing_pct": 0.0, "nunique_sample": 2,
            "missing_rows_file": 0, "nunique_file": 2, "sample_values": [0, 1]}
    told = sent_files([made_up_file("a.csv", [dict(same, name=n) for n in "abc"])])[0]
    for sent in told["columns"]:
        assert (sent["nunique_file"], sent["missing_rows_file"]) == (2, 0)


def test_the_model_is_sent_no_other_name_for_a_number_about_a_column():
    """Against a version that adds "constant": true or "nunique", worked out from the sample.

    Rule 8 explains the numbers of a column.  A number under a name that it
    does not explain has no rule, and the model may take it for a statement
    about the whole file.
    """
    told = sent_files([made_up_file("a.csv", [made_up_column("x", 0)])])[0]["columns"][0]
    assert set(told) == COLUMN_KEYS


def test_a_summary_without_whole_file_numbers_is_not_sent_the_sampled_ones_under_their_name():
    """Against `col.get("nunique_file", col["nunique_sample"])`.

    A summary made before this change has no whole-file numbers.  The tool may
    refuse it or send it without them.  It must not send 2, the number of
    values in the rows used, as "nunique_file", nor 0 as "missing_rows_file".
    """
    old = {"name": "treat", "dtype": "int64", "missing_pct": 0.0, "nunique_sample": 2,
           "sample_values": [0, 1]}
    try:
        told = sent_files([made_up_file("a.csv", [old])])[0]["columns"][0]
    except KeyError:
        return
    assert "nunique_file" not in told
    assert "missing_rows_file" not in told
