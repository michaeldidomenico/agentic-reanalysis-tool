"""Tests that the model is told which numbers describe the whole file and which a sample.

The sample values of a column come from the first 10 rows of its file and a
random 1000 of the others.  A column that is constant in those rows may vary in
the file.  So the tool also computes, from every row, the number of distinct
values of each column and the percent of rows with no value.  The model can use
these only if it is sent them, with the number of rows in the file and the
number of rows used, and if its instructions say what each number means.

No test can show that a model obeys its instructions.  These tests check what
the tool sends: the numbers for each file and each column, and rule 8 of the
instructions word for word.  The replies are made up.  No test uses the network.
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
from hypotheses_support import H1, new_project, reply_with, stand_in_model_service, start_one_run

from reanalysis_tool.spec_generator import format_schema_summary
from reanalysis_tool.summary_rows import rows_for_summary

# Rule 8 as Jake Bowers approved it.
RULE_8 = (
    "8. For each column the schema summary gives two numbers computed from every row of "
    'the file: "nunique_file", the number of distinct values, and "missing_pct_file", the '
    "percent of rows that have no value. The sample values and \"nunique_sample\" come only "
    'from the rows counted in "rows_used": the first 10 rows and a random sample of the '
    "others. Decide whether a column is constant or mostly missing from \"nunique_file\" and "
    '"missing_pct_file", not from the sample values. A column whose "nunique_file" is 1 is '
    "constant in the whole file, which is a reason to leave the analysis out, as rule 7 says."
)
# Two sentences of the rule before this one.  They told the model that it could
# not know whether a column is constant, which is no longer true.
OLD_SENTENCES = (
    "a value that is rare in the file may be absent from the summary",
    "The analyst will then know to check the whole file",
)
N_ROWS_IN_PROJECT = 1500


def request_sent(tmp_path, monkeypatch) -> dict:
    """The system and the user message that the tool really sends, each on one line.

    The project's data file has 1500 rows, so that 1010 of them are used and the
    two numbers differ.  Its columns are the ones that the made-up reply names,
    and `district`.  That column is 0 in every row used.  Among the rows after
    row 1010 that are not used, it is 7 in one and missing in 30 others, which
    is 30 / 1500 = 2.0 percent.
    """
    project = new_project(tmp_path, monkeypatch)
    row = np.arange(N_ROWS_IN_PROJECT)
    not_used = np.setdiff1d(np.arange(1010, N_ROWS_IN_PROJECT),
                            rows_for_summary(N_ROWS_IN_PROJECT, 10, 1000))
    district = np.zeros(N_ROWS_IN_PROJECT)
    district[not_used[0]] = 7
    district[not_used[1:31]] = np.nan
    data = pd.DataFrame({"m1": row % 2, "m3": row % 3, "treat": (row >= 750).astype(int),
                         "district": district})
    data.to_csv(project / "input" / "raw_data" / "data.csv", index=False)
    model_service = stand_in_model_service(monkeypatch)
    model_service.reply = reply_with([H1])
    start_one_run(project)
    messages = model_service.requests[0]["messages"]
    assert sorted(m["role"] for m in messages) == ["system", "user"]
    return {m["role"]: " ".join(m["content"].split()) for m in messages}


def test_the_text_for_the_model_repeats_the_numbers_of_the_summary():
    """`format_schema_summary` must pass both numbers on and not work them out again.

    No rule gives 123 rows used out of 77777, so a version that computes
    min(total_rows, 1010), or that counts anything itself, fails here.
    """
    summary = {"n_files": 1, "files": [{
        "filename": "made_up.csv",
        "format": "csv",
        "total_rows": 77777,
        "rows_used": 123,
        "columns": [{
            "name": "treat", "dtype": "int64", "missing_pct": 0.0, "nunique_sample": 2,
            "missing_pct_file": 0.0, "nunique_file": 2,
            "sample_values": [{"value": 0, "count": 100}, {"value": 1, "count": 23}],
        }],
    }]}
    sent = json.loads(format_schema_summary(summary))["files"][0]
    assert sent["total_rows"] == 77777
    assert sent["rows_used"] == 123


def test_the_request_holds_both_numbers_for_the_data_file(tmp_path, monkeypatch):
    """The real path, from the project's folder to the request."""
    user = request_sent(tmp_path, monkeypatch)["user"]
    about_the_file = user.split('"filename": "data.csv"')[1].split('"columns"')[0]
    assert f'"total_rows": {N_ROWS_IN_PROJECT},' in about_the_file
    assert '"rows_used": 1010,' in about_the_file


def test_the_text_for_the_model_repeats_the_whole_file_numbers_of_each_column():
    """`format_schema_summary` must pass the two whole-file numbers on as they are.

    No file gives these numbers: 0 distinct values in the file beside 2 in the
    rows used, and 12.3 percent missing in the file beside 0.0.  So a version
    that works either number out again from the other fields fails.  The zeros
    are there for a version that takes 0 for "not given" and puts the sampled
    number, or nothing, in its place.
    """
    made_up = [
        {"name": "treat", "dtype": "int64", "missing_pct": 0.0, "nunique_sample": 2,
         "missing_pct_file": 12.3, "nunique_file": 0,
         "sample_values": [{"value": 0, "count": 100}, {"value": 1, "count": 23}]},
        {"name": "income", "dtype": "float64", "missing_pct": 40.0, "nunique_sample": 5,
         "missing_pct_file": 0.0, "nunique_file": 4321,
         "sample_values": [1.5, 9.5, 2.5, 3.5, 4.5]},
    ]
    summary = {"n_files": 1, "files": [{
        "filename": "made_up.csv", "format": "csv", "total_rows": 77777, "rows_used": 123,
        "columns": made_up,
    }]}
    sent = json.loads(format_schema_summary(summary))["files"][0]["columns"]
    assert [c["name"] for c in sent] == ["treat", "income"]
    for told, given in zip(sent, made_up, strict=True):
        for name in ("nunique_file", "missing_pct_file", "nunique_sample", "missing_pct"):
            assert told[name] == given[name]
            assert type(told[name]) is type(given[name])


def test_the_request_holds_the_whole_file_numbers_of_a_column(tmp_path, monkeypatch):
    """The real path, from the project's folder to the request.

    `district` looks constant and complete in the rows used.  The model can
    learn otherwise only from the two numbers computed from the whole file.
    """
    user = request_sent(tmp_path, monkeypatch)["user"]
    about_the_column = user.split('"name": "district"')[1].split('"name":')[0]
    for name, value in [("nunique_sample", "1"), ("nunique_file", "2"),
                        ("missing_pct", "0.0"), ("missing_pct_file", "2.0")]:
        # The value must end there: "2.0" must not match 2.07, nor "1" match 12.
        assert re.search(rf'"{name}": {re.escape(value)}(?![\d.])', about_the_column), name


def test_nothing_in_the_request_says_first_1000_rows(tmp_path, monkeypatch):
    """The old heading above the summary and the old rule 8 both said so.

    It is no longer true, and a model that reads it would take a column that is
    constant in the summary to be constant at the top of the file only.
    """
    sent = request_sent(tmp_path, monkeypatch)
    for role in ("system", "user"):
        assert "first 1000 rows" not in sent[role].lower()


def test_rule_8_is_sent_word_for_word_between_rules_7_and_9(tmp_path, monkeypatch):
    """One changed word could tell the model to judge from the sample after all."""
    system = request_sent(tmp_path, monkeypatch)["system"]
    assert system.count(RULE_8) == 1
    before, after = system.split(RULE_8)
    assert before.endswith('return an empty list for "analyses_left_out". ')
    assert after.startswith(' 9. In the field named "hypotheses"')


def test_the_sentences_of_the_old_rule_8_are_no_longer_sent(tmp_path, monkeypatch):
    """They would tell the model to distrust a column that it can now judge exactly."""
    sent = request_sent(tmp_path, monkeypatch)
    for role in ("system", "user"):
        for sentence in OLD_SENTENCES:
            assert sentence not in sent[role]
