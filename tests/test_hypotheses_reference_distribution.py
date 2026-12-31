"""Tests that the plan summary keeps the reference distribution of each planned test.

A test compares a test statistic with a reference distribution: the
distribution of that statistic when the hypothesis tested is true.  The p-value
is then calculated from the two.  A plan may state all three, and they are
three different commitments.  "A t-statistic, compared with the randomization
distribution from 10,000 permuted assignments within blocks, two-sided p-value
2*min(upper_p, lower_p)" states each of them.

Until now an entry had `test_statistic` and `p_value_method`, and the rule told
the model that the way of getting the p-value "is" the reference distribution.
Jake Bowers separated them.  An entry now has `reference_distribution`, placed
between `test_statistic` and `p_value_method`, as the three stand in a test.

The new field is handled exactly as `p_value_method` is.  The model writes "not
stated" where the plan is silent.  The tool writes "not reported" where the
model gave nothing, and it never writes "not stated" itself: only the model
read the plan.  `test_hypotheses_repairs.py` holds the cases of a blank or
missing value, beside those of the other fields.

The replies are made up.  No test uses the network.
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

from reanalysis_tool.planned_hypotheses import PlannedHypothesis
from reanalysis_tool.spec_generator import load_spec

FIELD = "reference_distribution"
STATED = "randomization distribution from 10,000 permuted assignments within blocks"
# The fields of an entry in the order of the rule, which is the order of a test:
# the hypothesis, the statistic, what it is compared with, then the p-value.
ORDER = ["label", "statement", "outcomes", *ITEMS]


@pytest.fixture
def project(tmp_path, monkeypatch):
    return new_project(tmp_path, monkeypatch)


@pytest.fixture
def model_service(monkeypatch):
    return stand_in_model_service(monkeypatch)


def test_the_field_stands_between_the_statistic_and_the_p_value_in_the_tests_own_list():
    """A check of the tests' own list, which every other test here relies on."""
    place = ITEMS.index(FIELD)
    assert ITEMS[place - 1 : place + 2] == ("test_statistic", FIELD, "p_value_method")


def test_a_reference_distribution_that_the_model_states_is_kept_exactly(project, model_service):
    """In the file, in what the agent is handed, and when the file is read back.

    The way of getting the p-value is a different text here.  A tool that kept
    one of the two for both, or swapped them, would fail.
    """
    entry = {**H1, FIELD: STATED, "p_value_method": "2*min(upper_p, lower_p)"}
    model_service.reply = reply_with([entry, H3])

    handed, workspace = start_one_run(project)

    assert len(model_service.requests) == 1
    assert handed is not None
    assert handed.hypotheses[0].reference_distribution == STATED
    assert handed.hypotheses[0].p_value_method == "2*min(upper_p, lower_p)"
    assert summary_file(workspace)["hypotheses"] == [entry, H3]
    assert load_spec(workspace).hypotheses[0].reference_distribution == STATED
    assert load_spec(workspace).hypotheses[1].reference_distribution == H3[FIELD]


def test_not_stated_from_the_model_stays_not_stated(project, model_service):
    """ "not stated" is the model's report about the plan.  The tool does not relabel it."""
    entry = {**H10, FIELD: NOT_STATED}
    model_service.reply = reply_with([entry])

    _handed, workspace = start_one_run(project)

    assert summary_file(workspace)["hypotheses"] == [entry]


def test_an_entry_read_without_the_field_says_not_reported_and_never_not_stated():
    """The class that reads an entry marks a missing field as it marks its neighbour.

    "not stated" here would say that somebody read the plan and found no
    reference distribution in it, and nobody did.
    """
    read = PlannedHypothesis(statement="Bad news lowers turnout.")
    assert read.reference_distribution == NOT_REPORTED
    assert read.reference_distribution == read.p_value_method


def test_a_summary_saved_before_the_field_existed_can_still_be_read(tmp_path):
    """A run that finished earlier left entries with no reference distribution.

    Reading the file must not fail, and must change nothing else in it.  The
    field reads "not reported", because nobody asked that model for it.
    """
    old_entries = [{key: value for key, value in entry.items() if key != FIELD}
                   for entry in (H1, H10)]
    work = tmp_path / "work"
    work.mkdir()
    (work / "analysis_spec.json").write_text(json.dumps({
        "primary_outcome": "m1", "estimands": [VOTED], "analyses_left_out": [],
        "hypotheses": old_entries, "hypotheses_note": "",
    }))

    old = load_spec(tmp_path)

    assert [h.model_dump() for h in old.hypotheses] == [
        {**H1, FIELD: NOT_REPORTED}, {**H10, FIELD: NOT_REPORTED},
    ]
    assert old.hypotheses_note == ""


def test_the_form_asks_for_the_field_as_it_asks_for_the_p_value_s_method(project, model_service):
    """Required, free text, and in the place that the rule gives it.

    A field that is in the rule and not in the form is forbidden by the form,
    which allows no key that it does not list.  A model service that enforces
    the form would then never send the field.
    """
    model_service.reply = reply_with([H1])
    start_one_run(project)
    form = model_service.requests[0]["response_format"]["json_schema"]["schema"]
    entry = form["properties"]["hypotheses"]["items"]
    assert entry["properties"][FIELD] == entry["properties"]["p_value_method"]
    assert entry["properties"][FIELD] == {"type": "string"}
    assert list(entry["required"]) == ORDER
    assert list(entry["properties"]) == ORDER


def test_the_fields_keep_the_order_of_the_rule_wherever_they_are_listed(project, model_service):
    """In the rule that is sent, in the class, and in the file that the agent reads.

    A reader of the summary file meets the fields in this order.
    """
    model_service.reply = reply_with([H3])
    _handed, workspace = start_one_run(project)
    (system,) = [m for m in model_service.requests[0]["messages"] if m["role"] == "system"]
    rule = " ".join(system["content"].split())
    places = [rule.find(f" - {name}: ") for name in ORDER]
    assert -1 not in places
    assert places == sorted(places)
    assert list(PlannedHypothesis.model_fields) == ORDER
    assert list(summary_file(workspace)["hypotheses"][0]) == ORDER


def test_nothing_describes_the_p_value_s_method_as_the_reference_distribution():
    """The earlier rule said: "how the plan gets the p-value from the statistic, that
    is, the reference distribution".

    The request that is sent is searched in `test_instructions_as_approved.py`.
    Here the class is searched, with any description of its fields.  A reader
    of the code learns from those what each field holds.
    """
    described = " ".join(json.dumps(PlannedHypothesis.model_json_schema()).split())
    assert "that is, the reference distribution" not in described
    about_the_method = PlannedHypothesis.model_fields["p_value_method"].description or ""
    assert "is the reference distribution" not in " ".join(about_the_method.split())
