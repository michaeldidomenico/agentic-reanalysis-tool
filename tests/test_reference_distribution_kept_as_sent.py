"""The tool keeps a reference distribution as it keeps the way of getting the p-value.

`test_hypotheses_reference_distribution.py` holds the first tests of the field
`reference_distribution`.  A reviewer then wrote wrong versions of the tool
that passed them.  Those tests send texts that are short, in small letters and
without spaces around them, in the first or second entry of a list.  The tests
here send the other kinds of value.  Each asks for what the tool does with the
same value in `p_value_method`, the field beside it: Jake Bowers decided that
the two are handled alike, and that neither is ever filled from the other.

The docstring of each test names the wrong version that it is against.  The
replies are made up.  No test uses the network.
"""
from __future__ import annotations

import json

import pytest
from hypotheses_support import (
    H1,
    H3,
    H10,
    ITEMS,
    NOT_REPORTED,
    NOT_STATED,
    VOTED,
    new_project,
    reply_with,
    stand_in_model_service,
    start_one_run,
    summary_file,
)

from reanalysis_tool.planned_hypotheses import PlannedHypothesis, read_hypotheses
from reanalysis_tool.spec_generator import load_spec

FIELD = "reference_distribution"
NEIGHBOUR = "p_value_method"
ORDER = ["label", "statement", "outcomes", *ITEMS]


@pytest.fixture
def project(tmp_path, monkeypatch):
    return new_project(tmp_path, monkeypatch)


@pytest.fixture
def model_service(monkeypatch):
    return stand_in_model_service(monkeypatch)


def read_one(entry: dict) -> dict:
    """One entry as the tool keeps it."""
    kept, note = read_hypotheses([entry])
    assert note == ""
    return kept[0]


@pytest.mark.parametrize("words", [
    # Capital letters.  A tool that wrote the field in small letters passed before.
    "Student's t distribution with N - 2 degrees of freedom; Normal if N > 200",
    # Spaces around the text.  The tool keeps them in `p_value_method` too.
    "  exact permutation distribution within blocks \n",
    # A long text.  A tool that kept the first 120 characters passed before.
    "randomization distribution " + "from the blocked and clustered design " * 40,
    # The model's own spellings.  A tool that wrote "not stated" over them passed before.
    "Not Stated",
    "none",
    "N/A",
])
def test_a_reference_distribution_is_kept_character_for_character(project, model_service, words):
    """In what the agent is handed, in the saved file, and when the file is read back.

    The same words in `p_value_method` are kept in the same way.
    """
    entry = {**H10, FIELD: words}
    model_service.reply = reply_with([entry])

    handed, workspace = start_one_run(project)

    assert handed.hypotheses[0].reference_distribution == words
    assert summary_file(workspace)["hypotheses"] == [entry]
    assert load_spec(workspace).hypotheses[0].reference_distribution == words
    assert read_one({**H10, NEIGHBOUR: words})[NEIGHBOUR] == words


def test_not_stated_is_kept_beside_a_p_value_method_that_is_stated(project, model_service):
    """Against a tool that fills a silent plan's reference distribution from its neighbour.

    In H10 both fields can say "not stated", so a tool that copied one into the
    other would change nothing there.  Here one plan gives a formula for the
    p-value and no distribution, and another gives the distribution only.
    """
    no_distribution = {**H1, FIELD: NOT_STATED}
    no_method = {**H3, NEIGHBOUR: NOT_STATED}
    model_service.reply = reply_with([no_distribution, no_method])

    _handed, workspace = start_one_run(project)

    assert summary_file(workspace)["hypotheses"] == [no_distribution, no_method]


def test_the_same_words_in_both_fields_are_kept_in_both():
    """Against a tool that treats a repeated text as a mistake of the model.

    A plan may say only "permutation test with 5000 draws", and a model may
    then write those words for the distribution and for the method.
    """
    words = "permutation test with 5000 draws"
    kept = read_one({**H1, FIELD: words, NEIGHBOUR: words})
    assert (kept[FIELD], kept[NEIGHBOUR]) == (words, words)


@pytest.mark.parametrize(("sent", "kept"), [
    # A model service that does not enforce the form may send any of these.
    # The tool keeps a number as text and joins the texts of a list, as it
    # does for every other field of an entry.
    (10000, "10000"),
    (0.05, "0.05"),
    (["t distribution", "n - 2 degrees of freedom"], "t distribution; n - 2 degrees of freedom"),
    ([], NOT_REPORTED),
    ({"name": "t distribution"}, NOT_REPORTED),
    (None, NOT_REPORTED),
    ("", NOT_REPORTED),
    ("  \n", NOT_REPORTED),
])
def test_a_value_that_is_not_text_is_read_as_it_is_for_the_p_value_s_method(sent, kept):
    """Against a tool that handles the new field apart from its neighbour.

    One wrong version marked every number and list in the new field "not
    reported".  Another kept a dict in the new field as text.
    """
    assert read_one({**H1, FIELD: sent})[FIELD] == kept
    assert read_one({**H1, NEIGHBOUR: sent})[NEIGHBOUR] == kept


def test_every_entry_of_a_long_list_gets_the_tool_s_mark_and_not_the_model_s(
    project, model_service,
):
    """Against a repair that reaches only the first entries, or depends on the neighbour.

    One wrong version wrote "not stated" in the third and later entries.
    Another wrote "not stated" when the entry lacked `p_value_method` as well.
    A third left the key out of the saved file when the list had more than two
    entries.  Here five entries lack the field, and the last lacks both.
    """
    without = {key: value for key, value in H1.items() if key != FIELD}
    sent = [{**without, "label": f"H{n}"} for n in range(1, 6)]
    del sent[4][NEIGHBOUR]
    model_service.reply = reply_with(sent)

    handed, workspace = start_one_run(project)

    saved = summary_file(workspace)["hypotheses"]
    assert [entry[FIELD] for entry in saved] == [NOT_REPORTED] * 5
    assert [h.reference_distribution for h in handed.hypotheses] == [NOT_REPORTED] * 5
    assert saved[4][NEIGHBOUR] == NOT_REPORTED
    assert all(list(entry) == ORDER for entry in saved)
    assert [entry[NEIGHBOUR] for entry in saved[:4]] == [H1[NEIGHBOUR]] * 4


def test_the_class_takes_no_reference_distribution_from_the_p_value_s_method():
    """Against a class that fills the missing field from its neighbour.

    A summary saved before the field existed has a `p_value_method` in each
    entry, and reading it must not make a reference distribution of that text.
    """
    read = PlannedHypothesis(statement="Bad news lowers turnout.",
                             p_value_method="two-sided p-value from a Normal approximation")
    assert read.reference_distribution == NOT_REPORTED


def test_reading_a_summary_saved_before_the_field_existed_leaves_the_file_as_it_was(tmp_path):
    """Against a tool that writes the file again when it reads it.

    The agents of the earlier run read the file itself.  A file that changed
    after they read it would no longer be the record of what they were handed.
    """
    old_entries = [
        {key: value for key, value in entry.items() if key != FIELD} for entry in (H1, H3, H10)
    ]
    work = tmp_path / "work"
    work.mkdir()
    file = work / "analysis_spec.json"
    file.write_text(json.dumps({
        "primary_outcome": "m1", "estimands": [VOTED], "analyses_left_out": [],
        "hypotheses": old_entries, "hypotheses_note": "",
    }))
    before = file.read_bytes()

    old = load_spec(tmp_path)

    assert file.read_bytes() == before
    assert [h.reference_distribution for h in old.hypotheses] == [NOT_REPORTED] * 3
    assert [h.p_value_method for h in old.hypotheses] == [
        entry[NEIGHBOUR] for entry in (H1, H3, H10)
    ]
