"""Tests of what the tool tells the model about the plan's hypotheses.

The tool sends the model two things: instructions in words, and a form that a
model service may enforce on the reply.  No test can show that a model obeys
its instructions, and a check of words is weaker than a check of behaviour.
These tests guard against three faults: a form that disagrees with the class
that reads the reply, a part of the form that the instructions never explain,
and instructions that invite the model to fill a silence of the plan.

The wording of the rule itself needs a person's reading.  The rule is
`HYPOTHESES_RULE` in `src/reanalysis_tool/planned_hypotheses.py`.
"""
from __future__ import annotations

import pytest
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

from reanalysis_tool.spec_generator import AnalysisSpec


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


def hypotheses_rule(request_sent) -> str:
    """The part of the instructions about hypotheses: rule 9, the last rule."""
    told = instructions(request_sent)
    return told[told.index(" 9. "):]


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
        # Free text, and no list of allowed values: the plan's words go here.
        assert entry["properties"][key]["type"] == "string"
        assert "enum" not in entry["properties"][key]
    assert entry["properties"]["outcomes"]["type"] == "array"
    assert entry["properties"]["outcomes"]["items"]["type"] == "string"
    # The class that reads the reply has the same parts, and no other.
    read_back = AnalysisSpec.model_validate(reply_with([H1])).hypotheses[0]
    assert set(read_back.model_dump()) == EVERY_PART


def test_the_instructions_explain_every_part_of_an_entry(request_sent):
    """The instructions name the list, each of its parts, and what each part holds."""
    rule = hypotheses_rule(request_sent)
    assert "hypotheses" in rule
    for part in sorted(EVERY_PART):
        assert f"{part}:" in rule, f"the instructions never explain `{part}`"
    lowered = rule.lower()
    for words in (
        "weak", "sharp", "potential outcomes", "other than zero",
        "t-statistic", "wilcoxon", "stephenson",
        "randomization inference", "one-sided", "two-sided", "significance level",
        "confidence interval", "confirmatory", "exploratory",
    ):
        assert words in lowered, f"the instructions never mention: {words}"


def test_the_instructions_ask_for_the_hypotheses_of_analyses_left_out(request_sent):
    """A hypothesis belongs in the list whether or not the data allow its test."""
    lowered = hypotheses_rule(request_sent).lower()
    assert "whether or not" in lowered
    assert "analyses_left_out" in lowered


def test_the_instructions_give_no_default_for_a_test(request_sent):
    """Where the plan is silent the model writes "not stated" and supplies nothing.

    Rules 3 and 4 of the instructions give defaults: OLS, and HC2 standard
    errors.  A default for a test would be worse.  A summary that says
    "two-sided, 0.05" where the plan says nothing would present the tool's
    choice as the plan's commitment, and would remove the variation among the
    agents' choices that we want to see.  The same holds for the list itself: a
    plan with no hypothesis gets an empty list, and no hypothesis made from its
    outcomes.
    """
    rule = hypotheses_rule(request_sent)
    assert f'"{NOT_STATED}"' in rule
    lowered = rule.lower()
    assert "only what the plan states" in lowered
    assert "rules 3 and 4 do not apply" in lowered
    assert "empty list for hypotheses" in lowered
    assert "do not make a hypothesis" in lowered
    assert "do not infer" in lowered
    # The words that offer a default in rules 3 and 4 appear nowhere in this rule.
    assert "default to" not in lowered
