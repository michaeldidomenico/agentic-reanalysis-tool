"""An exclusion that the plan states is never marked "not stated".

A plan may say that the researchers will exclude some observations.  Rule 2 of
the instructions has the model write one item in "exclusion_rules" for each
such statement, with the column of the data that the statement uses in the
field "column".  Some statements use two columns ("drop respondents younger
than 18 or with no recorded village"), and some use none ("drop the pilot
villages" in data with no column for the pilot).  The instructions once had the
model write "not stated" in "column" for both.

Everywhere else in the summary "not stated" means that the plan did not say,
and the task of each analyst agent says that the choice is then the agent's.
An agent that read "not stated" in an exclusion that the plan does state could
take the exclusion for optional.  Jake Bowers, the owner of the tool, approved
other words: "several columns" when the statement uses more than one column,
and "no column" when it uses none.

The tests below check three things.  The model is told the two new values.  No
rule tells it to write "not stated" in a field of an exclusion.  The tool saves
the two values as the model sent them and never writes "not stated" over them.
"""
from __future__ import annotations

import json

import approved_rules
import pytest
from hypotheses_support import (
    H1,
    NOT_STATED,
    VOTED,
    new_project,
    reply_with,
    stand_in_model_service,
    start_one_run,
    summary_file,
)

from reanalysis_tool.spec_generator import load_spec

# What the model writes in "column", and the case in which rule 2 asks for it.
SEVERAL_COLUMNS = "several columns"
NO_COLUMN = "no column"

# One made-up exclusion for each value.  "operation" holds the plan's whole
# condition in the plan's words, as rule 2 asks in these two cases.
USES_TWO_COLUMNS = {
    "description": "We drop respondents younger than 18 or with no recorded village.",
    "column": SEVERAL_COLUMNS,
    "operation": "younger than 18 or with no recorded village",
    "estimated_rows_affected": None,
}
USES_NO_COLUMN = {
    "description": "We drop the villages of the pilot study.",
    "column": NO_COLUMN,
    "operation": "village was part of the pilot study",
    "estimated_rows_affected": None,
}


def _rule_2_in(instructions: str) -> str:
    """Rule 2 as it stands in a text of the instructions, from "2. " to rule 3."""
    start = instructions.index(" 2. If the plan says that the researchers will exclude")
    end = instructions.index(" 3. In the field named ")
    assert start < end
    return instructions[start + 1 : end]


@pytest.fixture
def one_run(tmp_path, monkeypatch):
    """One run of a made-up project whose model reply holds the two exclusions."""
    project = new_project(tmp_path, monkeypatch)
    model_service = stand_in_model_service(monkeypatch)
    estimand = {**VOTED, "exclusion_rules": [USES_TWO_COLUMNS, USES_NO_COLUMN]}
    model_service.reply = reply_with([H1], estimands=[estimand])
    handed, workspace = start_one_run(project)
    return model_service.requests[0], handed, workspace


@pytest.fixture
def rule_2_sent(one_run) -> str:
    """Rule 2 in the system message that the tool really sent."""
    request, _, _ = one_run
    (system,) = [m for m in request["messages"] if m["role"] == "system"]
    return _rule_2_in(" ".join(system["content"].split()))


def test_only_rule_2_of_the_approved_text_is_about_exclusions():
    """A guard on the tests below, which read rule 2 alone.

    If a later text speaks of "exclusion_rules" in another rule, those tests
    must read that rule too.
    """
    about = [n for n, rule in enumerate(approved_rules.RULES, 1) if "exclusion_rules" in rule]
    assert about == [2]


def test_the_approved_rule_2_names_the_two_values_and_never_says_not_stated():
    """A guard on `approved_rules.py`.  It fails if the copy holds the older rule 2."""
    rule = approved_rules.RULE_2
    assert f'write "{SEVERAL_COLUMNS}" in "column"' in rule
    assert f'write "{NO_COLUMN}" there' in rule
    assert NOT_STATED not in rule.lower()


def test_the_model_is_told_to_write_several_columns_or_no_column(rule_2_sent):
    """The request that is really sent is read, not a constant of the tool."""
    assert f'If the statement uses more than one column, write "{SEVERAL_COLUMNS}" in "column".' in (
        rule_2_sent
    )
    assert f'If it uses no column of the data, write "{NO_COLUMN}" there.' in rule_2_sent
    assert rule_2_sent == approved_rules.RULE_2


def test_the_model_is_never_told_to_write_not_stated_in_an_exclusion(rule_2_sent, one_run):
    """Not in rule 2, and not in a description of the form that the reply must follow.

    A sentence taken out of the rule could come back as the description of the
    field "column" in the form, and the model reads that too.
    """
    assert NOT_STATED not in rule_2_sent.lower()
    request, _, _ = one_run
    form = request["response_format"]["json_schema"]["schema"]
    form_of_an_exclusion = form["properties"]["estimands"]["items"]["properties"]["exclusion_rules"]
    assert NOT_STATED not in json.dumps(form_of_an_exclusion).lower()


def test_the_two_values_are_saved_as_the_model_sent_them(one_run):
    """The agent is handed, and finds in its folder, the exclusions as sent.

    The tool writes "not stated" where the model left the estimator or the
    standard errors blank.  It must not do the same to "column": "several
    columns" and "no column" are not blanks, and the plan states the exclusion.
    This test passes before the rule changes, because the tool never rewrote
    "column".  It is here so that no later repair does.
    """
    _, handed, workspace = one_run
    sent = [USES_TWO_COLUMNS, USES_NO_COLUMN]

    (estimand,) = handed.estimands
    assert [rule.model_dump() for rule in estimand.exclusion_rules] == sent

    (in_file,) = summary_file(workspace)["estimands"]
    assert in_file["exclusion_rules"] == sent

    (read_again,) = load_spec(workspace).estimands
    assert [rule.model_dump() for rule in read_again.exclusion_rules] == sent
    assert [rule.column for rule in read_again.exclusion_rules] == [SEVERAL_COLUMNS, NO_COLUMN]


def test_no_exclusion_of_the_saved_summary_says_not_stated(one_run):
    """Nothing between the model's reply and the saved file writes "not stated" in an exclusion."""
    _, handed, workspace = one_run
    (in_file,) = summary_file(workspace)["estimands"]
    assert NOT_STATED not in json.dumps(in_file["exclusion_rules"]).lower()
    (estimand,) = handed.estimands
    for rule in estimand.exclusion_rules:
        assert NOT_STATED not in rule.model_dump_json().lower()
