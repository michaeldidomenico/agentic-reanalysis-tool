"""Tests of what the tool tells the model about the plan's hypotheses.

The tool sends the model two things: instructions in words, and a form that a
model service may enforce on the reply.  No test can show that a model obeys
its instructions, and a check of words is weaker than a check of behaviour.
These tests guard against three faults: a form that disagrees with the class
that reads the reply, a part of the form that the instructions never explain,
and instructions that invite the model to fill a silence of the plan.

The wording of the rule itself needs a person's reading: no check of words can
show what a rule tells a model to do.  The rule is `HYPOTHESES_RULE` in
`src/reanalysis_tool/planned_hypotheses.py`.
"""
from __future__ import annotations

import pytest
from approved_rules import RULE_9
from hypotheses_support import (
    EVERY_PART,
    H1,
    ITEMS,
    NOT_STATED,
    new_project,
    reply_with,
    stand_in_model_service,
    start_one_run,
)

from reanalysis_tool.planned_hypotheses import HYPOTHESES_RULE
from reanalysis_tool.spec_generator import AnalysisSpec

# The one sentence of rule 9 that may hold the word "default".
AGAINST_THE_SOFTWARE_S_DEFAULT = (
    "If the plan says only which software the researchers will use, such as \"We will use "
    "the reg command in Stata\", write those words and do not add what the software does by "
    "default."
)


@pytest.fixture
def project(tmp_path, monkeypatch):
    return new_project(tmp_path, monkeypatch)


@pytest.fixture
def model_service(monkeypatch):
    return stand_in_model_service(monkeypatch)


@pytest.fixture
def request_sent(project, model_service) -> dict:
    """What the tool sent to the model service for one run."""
    model_service.reply = reply_with([H1])
    start_one_run(project)
    return model_service.requests[0]


def instructions(request_sent) -> str:
    """The tool's instructions to the model, with each line break made a space."""
    (system,) = [m for m in request_sent["messages"] if m["role"] == "system"]
    return " ".join(system["content"].split())


def test_the_form_requires_the_list_and_every_part_of_an_entry(request_sent):
    """A model service that enforces the form cannot then leave a part out.

    The form is written by hand, apart from the class that reads the reply, and
    it forbids any key that it does not list.  If the two disagreed, a service
    that enforces the form would drop a part that the class expects.  So this
    test compares them key by key.
    """
    form = request_sent["response_format"]["json_schema"]["schema"]
    assert "hypotheses" in form["required"]
    listed = form["properties"]["hypotheses"]
    assert listed["type"] == "array"
    # A plan may state no hypothesis, or many.  The form sets no number.
    assert "minItems" not in listed
    assert "maxItems" not in listed
    entry = listed["items"]
    assert entry["type"] == "object"
    assert entry["additionalProperties"] is False
    assert set(entry["properties"]) == EVERY_PART
    assert set(entry["required"]) == EVERY_PART
    for key in ("label", "statement", *ITEMS):
        # Free text and nothing else: no allowed values, no limit of length, and
        # no value for the service to fill in.  The plan's words go here.
        assert entry["properties"][key] == {"type": "string"}
    assert entry["properties"]["outcomes"] == {"type": "array", "items": {"type": "string"}}
    # The class that reads the reply has the same parts, and no other.
    read_back = AnalysisSpec.model_validate(reply_with([H1])).hypotheses[0]
    assert set(read_back.model_dump()) == EVERY_PART


def test_the_rule_about_hypotheses_is_sent_and_explains_every_part(request_sent):
    """The model receives the rule, and the rule names each part of an entry.

    This guards against a part of the form that the instructions never explain,
    and against a rule that is written and never sent.  So the parts are looked
    for in the request that the tool sent, and the rule that is sent is the one
    that Jake Bowers approved (`approved_rules.py`).
    """
    sent = instructions(request_sent)
    assert " ".join(HYPOTHESES_RULE.split()) in sent
    assert RULE_9 in sent
    for part in sorted(EVERY_PART):
        assert sent.count(f"- {part}:") == 1, f"the rule sent does not explain `{part}` once"


def test_the_rule_offers_the_model_s_label_and_no_default(request_sent):
    """Where the plan is silent the model writes "not stated" and supplies nothing.

    Rules 3 and 4 of the instructions once gave defaults: OLS, and HC2 standard
    errors.  They no longer do.  A summary that says "two-sided, 0.05" where
    the plan says nothing would present the tool's choice as the plan's
    commitment, and would remove the variation among the agents' choices that
    we want to see.

    A check of words cannot show that the rule forbids a default: a rule may
    hold every right phrase and still say the opposite.  So this test checks
    two things only.  The rule gives the model the label, and it does not use
    the word by which rules 3 and 4 once offered a default.

    The approved rule uses that word once, and against a default: a plan that
    says only which software the researchers will use is recorded in those
    words, and the model must "not add what the software does by default".
    That one sentence is taken out before the search, in the constant and in
    the rule that is sent.
    """
    for rule_9 in (HYPOTHESES_RULE, instructions(request_sent).split(" 9. ")[1]):
        rule_9 = " ".join(rule_9.split())
        assert f'"{NOT_STATED}"' in rule_9
        assert rule_9.count(AGAINST_THE_SOFTWARE_S_DEFAULT) == 1
        assert "default" not in rule_9.replace(AGAINST_THE_SOFTWARE_S_DEFAULT, "").lower()
