"""Tests that the model is told which numbers describe the whole file and which a sample.

The sample values of a column come from the first 10 rows of its file and a
random 1000 of the others.  A column that is constant in those rows may vary in
the file.  So the tool also computes, from every row, the number of distinct
values of each column and the number of rows in which it has no value.  The
model can use these only if it is sent them, with the number of rows in the file
and the number of rows used, and if its instructions say what each number means.

No test can show that a model obeys its instructions.  These tests check what
the tool sends: the numbers for the file and for a column, the line above the
summary, and rule 8 of the instructions word for word.  They read the request
that the tool really sends for a made-up project.  The replies are made up.  No
test uses the network.
"""
from __future__ import annotations

import re

from whole_file_support import (
    EARLIER_PARTS,
    EARLIER_SENTENCES,
    HEADING_AFTER_TITLE,
    N_ROWS_IN_PROJECT,
    RULE_8,
    request_sent,
)

# Two sentences of rule 1 name a number of a column, and each is allowed as it
# stands here.  The first says what the summary gives for a column.  The second
# judges whether a column is binary from "nunique_file", the count from every
# row of the file, as rule 8 asks, and not from the sample values.
WHAT_THE_SUMMARY_GIVES_IN_RULE_1 = (
    'The schema summary gives the column\'s type, its "nunique_file" and its sample values.'
)
BINARY_EXAMPLE_IN_RULE_1 = 'If "nunique_file" is then above 2, do not choose the column for its name.'


def test_the_request_holds_both_numbers_for_the_data_file(tmp_path, monkeypatch):
    """The real path, from the project's folder to the request."""
    user = request_sent(tmp_path, monkeypatch)["user"]
    about_the_file = user.split('"filename": "data.csv"')[1].split('"columns"')[0]
    assert f'"total_rows": {N_ROWS_IN_PROJECT},' in about_the_file
    assert '"rows_used": 1010,' in about_the_file


def test_the_request_holds_the_whole_file_numbers_of_a_column(tmp_path, monkeypatch):
    """The real path, from the project's folder to the request.

    `district` looks constant and complete in the rows used.  The model can
    learn otherwise only from the two numbers computed from the whole file: 2
    values, and 30 rows with no value.
    """
    user = request_sent(tmp_path, monkeypatch)["user"]
    about_the_column = user.split('"name": "district"')[1].split('"name":')[0]
    for name, value in [("nunique_sample", "1"), ("nunique_file", "2"),
                        ("missing_pct", "0.0"), ("missing_rows_file", "30")]:
        # The value must end there: "30" must not match 30.0 or 300, nor "1" match 12.
        assert re.search(rf'"{name}": {re.escape(value)}(?![\d.])', about_the_column), name


def test_the_line_above_the_summary_says_which_numbers_come_from_every_row(tmp_path,
                                                                           monkeypatch):
    """The model reads this line just before the numbers.

    The line before this change said that the summary is computed from the
    rows used, which is now false of two numbers of each column.
    """
    user = request_sent(tmp_path, monkeypatch)["user"]
    assert user.count("## Data Schema Summary") == 1
    between_title_and_summary = user.split("## Data Schema Summary")[1].split("{")[0]
    assert between_title_and_summary.strip() == HEADING_AFTER_TITLE


def test_nothing_in_the_request_says_first_1000_rows(tmp_path, monkeypatch):
    """A still older line above the summary, and a still older rule 8, both said so.

    A model that reads it would take a column that is constant in the summary
    to be constant at the top of the file only.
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


def test_no_sentence_of_the_two_earlier_versions_of_rule_8_is_sent(tmp_path, monkeypatch):
    """Against versions that keep an earlier sentence, in rule 8, after rule 9 or elsewhere.

    The first version told the model not to leave an analysis out for a column
    that looks constant.  The second called a column with one value constant
    whatever its blank rows, and named a percent that the tool no longer sends.
    The parts also hold wordings of two later versions.  The latest of them
    said that blank rows may be the second value of a column and told the model
    to keep the analysis, which rule 8 no longer says.
    """
    assert len(EARLIER_SENTENCES) == 6 + 4
    for earlier in EARLIER_SENTENCES + EARLIER_PARTS:
        # Otherwise this test would forbid the rule that the test above demands.
        assert earlier not in RULE_8, earlier
    sent = request_sent(tmp_path, monkeypatch)
    for role in ("system", "user"):
        for earlier in EARLIER_SENTENCES + EARLIER_PARTS:
            assert earlier not in sent[role], earlier


def test_only_rules_1_and_8_say_how_many_values_a_column_takes(tmp_path, monkeypatch):
    """Against a sentence added to rule 1 or rule 7 that judges from the sample.

    Rule 1 has two sentences that Jake Bowers approved, given above.  They tell
    the model to compare a column with the plan, and they name "nunique_file",
    the number computed from every row, for the example of a binary variable.
    Each is taken out once, whole, so that the same words in any other sentence
    are still found.  Outside those two sentences and rule 8 the instructions
    name none of the numbers of a column and do not speak of sample values.
    "constant" appears outside rule 8 only in "a constant effect", in the rule
    about hypotheses.
    """
    system = request_sent(tmp_path, monkeypatch)["system"]
    rest = system.replace(RULE_8, "")
    for approved in (WHAT_THE_SUMMARY_GIVES_IN_RULE_1, BINARY_EXAMPLE_IN_RULE_1):
        assert rest.count(approved) == 1, approved
        rest = rest.replace(approved, "")
    for name in ("nunique_sample", "nunique_file", "missing_pct", "missing_rows_file",
                 "rows_used", "total_rows"):
        assert name not in rest, name
    assert "sample values" not in rest
    assert rest.count("constant") == rest.count("a constant effect")
    assert "mostly missing" not in rest
