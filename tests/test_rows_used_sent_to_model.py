"""Tests that the model is told how many rows of each file the summary is computed from.

The summary of a data file is computed from its first 10 rows and a random 1000
of the others.  A column that is constant in those rows may vary in the file.
The model can allow for that only if it reads, for each file, the number of rows
in the file and the number of rows used, and if its instructions say what the
two numbers mean.

No test can show that a model obeys its instructions.  These tests check what
the tool sends: the two numbers for each file, and rule 8 of the instructions
word for word.  The replies are made up.  No test uses the network.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from hypotheses_support import H1, new_project, reply_with, stand_in_model_service, start_one_run

from reanalysis_tool.spec_generator import format_schema_summary

# Rule 8 as Jake Bowers approved it.
RULE_8 = (
    '8. The schema summary of each file is computed from the rows counted in "rows_used", '
    'out of the "total_rows" rows of the file: the first 10 rows and a random sample of '
    'the others. When "rows_used" is smaller than "total_rows", a value that is rare in '
    "the file may be absent from the summary, and a column may look constant or mostly "
    "missing when it is not. So for such a file do not leave an analysis out only because "
    "a column looks constant or mostly missing in the summary. In that case describe the "
    'column in the field named "decision_notes". The analyst will then know to check the '
    'whole file. When "rows_used" equals "total_rows", the summary shows every row of the '
    "file, and a constant column is a reason to leave the analysis out, as rule 7 says."
)
N_ROWS_IN_PROJECT = 1500


def request_sent(tmp_path, monkeypatch) -> dict:
    """The system and the user message that the tool really sends, each on one line.

    The project's data file has 1500 rows, so that 1010 of them are used and the
    two numbers differ.  Its columns are the ones that the made-up reply names.
    """
    project = new_project(tmp_path, monkeypatch)
    row = np.arange(N_ROWS_IN_PROJECT)
    data = pd.DataFrame({"m1": row % 2, "m3": row % 3, "treat": (row >= 750).astype(int)})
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
