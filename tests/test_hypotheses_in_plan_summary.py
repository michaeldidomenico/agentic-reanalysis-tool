"""Tests that the plan summary keeps the plan's hypotheses and their planned tests.

Before the runs, the tool asks a model to summarize the pre-analysis plan.  Until
now the tool asked for the models to fit: an outcome, a treatment, covariates and
a kind of standard error.  It asked for no hypothesis and for no test.  A plan
that says "we test H1 with a one-sided test at the 0.05 level and adjust the
p-values of H1 to H4 by the Benjamini-Hochberg procedure" lost all of that in the
summary.

Jake Bowers's point: a list of the hypotheses to be tested, with a plan for
testing them, is what most pre-analysis plans are for.  The analysis plan
template of the Office of Evaluation Sciences has the sections "Hypotheses",
"Confirmatory Analyses" and "Inference Criteria, Including any Adjustments for
Multiple Comparisons".  The EGAP guide to pre-analysis plans asks for the same.

A planned test has several parts, and the summary keeps them apart:

- the hypothesis tested.  It may be weak, about an average (ATE = 0, ITT = 0),
  or sharp, about the potential outcomes of every unit.  It need not be a
  hypothesis of no effect: a researcher may test a set of hypothesized effects
  and invert those tests to make a confidence interval;
- the test statistic, such as a t-statistic, a Wilcoxon rank statistic, or a
  Stephenson rank statistic with a chosen s;
- how the plan gets the p-value, the side, the level, and any adjustment for
  several tests.

Yokum and Bowers (2024) add a limit: a plan may or may not include hypothesis
statements, and a plan may be wholly exploratory.  So two labels mark what the
summary lacks.  "not stated" is the model's word: the plan does not give the
item.  "not reported" is the tool's word: the model left the item blank.  The
tool supplies no value of its own, because where a plan is silent each agent
chooses, and the variation among their choices is something we study.

These tests check which replies the tool accepts and what the agents are handed.
The replies are made up.  No test uses the network.
"""
from __future__ import annotations

import json

import pytest
from hypotheses_support import (
    H1,
    H2,
    H3,
    H10,
    NO_COLUMN_FOR_EQ13,
    NOT_REPORTED,
    VOTED,
    new_project,
    reply_with,
    stand_in_model_service,
    start_one_run,
    summary_file,
)

from reanalysis_tool.spec_generator import load_spec


@pytest.fixture
def project(tmp_path, monkeypatch):
    return new_project(tmp_path, monkeypatch)


@pytest.fixture
def model_service(monkeypatch):
    return stand_in_model_service(monkeypatch)


# ---- The hypotheses reach the agents ---------------------------------------------


def test_each_hypothesis_and_its_planned_test_reach_the_agent_s_folder(project, model_service):
    """The model reports four hypotheses.  The agent finds all four, unchanged.

    H3 comes first to show that the tool keeps the plan's order and does not
    sort by label.  Two of the four have no label, and the tool keeps both.  H3
    is a sharp hypothesis about effects other than zero, with a Stephenson rank
    statistic and an inverted test.  For H2 the model wrote "not stated"
    everywhere.  The tool changes no word: "none", "5 percent" and "not stated"
    are three different answers, and each belongs to its own hypothesis.
    """
    model_service.reply = reply_with([H3, H1, H2, H10])

    summary, workspace = start_one_run(project)

    assert len(model_service.requests) == 1, "the tool refused the reply and asked again"
    assert summary is not None
    kept = summary_file(workspace)
    assert kept["hypotheses"] == [H3, H1, H2, H10]
    assert kept["hypotheses_note"] == ""
    # The file can be read back whole.
    assert [h.model_dump() for h in load_spec(workspace).hypotheses] == [H3, H1, H2, H10]


def test_a_hypothesis_is_kept_when_its_analysis_is_left_out(project, model_service):
    """The plan states H10, and the data have no column for its outcome.

    The hypothesis is part of the plan whether or not these data allow the test.
    A reader of the summary should see H10 among the hypotheses and, beside it,
    that its analysis was left out.  The analysis of H1 goes ahead.
    """
    model_service.reply = reply_with([H1, H10], estimands=(VOTED,), left_out=(NO_COLUMN_FOR_EQ13,))

    summary, workspace = start_one_run(project)

    assert len(model_service.requests) == 1
    assert summary is not None
    kept = summary_file(workspace)
    assert kept["hypotheses"] == [H1, H10]
    assert kept["analyses_left_out"] == [NO_COLUMN_FOR_EQ13]
    assert [e["outcome_column"] for e in kept["estimands"]] == ["m1"]


def test_a_plan_with_no_hypothesis_gives_an_empty_list(project, model_service):
    """A wholly exploratory plan states no hypothesis, and the summary says so.

    Yokum and Bowers (2024) give the example of a plan that reads "This study is
    exploratory; there are no predictions".  An empty list is the model's
    report that the plan states none, so the tool adds no note.
    """
    model_service.reply = reply_with([])

    summary, workspace = start_one_run(project)

    assert len(model_service.requests) == 1
    assert summary is not None
    assert summary_file(workspace)["hypotheses"] == []
    assert summary_file(workspace)["hypotheses_note"] == ""


# ---- Replies that the tool repairs ------------------------------------------------


@pytest.mark.parametrize("sent", ["absent", None, "none", {"H1": "raises the vote"}])
def test_a_reply_with_no_list_of_hypotheses_keeps_the_rest_of_the_summary(
    project, model_service, sent,
):
    """An empty list means "the plan states none".  A missing list means nothing.

    Some model services do not enforce the form that the tool sends, and a model
    may then return no list, or something that is not a list.  The models to fit
    are still of use to the agents, so the tool keeps the summary.  It writes
    null where the list would be, and a sentence that says the model reported
    no list.  Nobody can then mistake a model that did not answer for a plan
    with no hypothesis.  The tool does not ask again: it would send the same
    request and get the same reply.
    """
    reply = reply_with(sent)
    if sent == "absent":
        del reply["hypotheses"]
    model_service.reply = reply

    summary, workspace = start_one_run(project)

    assert len(model_service.requests) == 1
    assert summary is not None
    kept = summary_file(workspace)
    assert kept["hypotheses"] is None
    assert "the model reported no list of hypotheses" in kept["hypotheses_note"].lower()
    assert [e["outcome_column"] for e in kept["estimands"]] == ["m1"]
    assert load_spec(workspace).hypotheses is None


@pytest.mark.parametrize("faulty", [
    {**H2, "statement": ""},
    {**H2, "statement": "   "},
    {**H2, "statement": None},
    {key: value for key, value in H2.items() if key != "statement"},
    {**H2, "label": "H2", "statement": ""},
    "H2: bad news lowers turnout",
])
def test_an_entry_that_states_no_hypothesis_is_dropped_and_counted(
    project, model_service, faulty,
):
    """An entry with no statement is not a hypothesis, whatever its label.

    The tool drops that entry and keeps the others, in their order.  It says in
    the summary how many entries it dropped, so that the reader knows the list
    may be short of the plan's.
    """
    model_service.reply = reply_with([H1, faulty, H3])

    summary, workspace = start_one_run(project)

    assert len(model_service.requests) == 1
    assert summary is not None
    kept = summary_file(workspace)
    assert kept["hypotheses"] == [H1, H3]
    assert "1 entry" in kept["hypotheses_note"]


@pytest.mark.parametrize(("place", "item", "blank"), [
    (0, "hypothesis_tested", ""),
    (1, "null_type", "   "),
    (0, "test_statistic", None),
    (1, "p_value_method", "absent"),
    (0, "sidedness", "absent"),
    (1, "significance_level", None),
    (0, "multiple_testing_adjustment", ""),
    (1, "test_inversion", "absent"),
    (0, "role", "  "),
])
def test_an_item_that_the_model_left_blank_is_marked_not_reported(
    project, model_service, place, item, blank,
):
    """One hypothesis has a blank where an item of its test should be.

    The tool keeps the hypothesis and writes "not reported" in the blank place.
    It does not write "not stated": only the model, which read the plan, can say
    that the plan omits the item.  It copies nothing from the other hypothesis,
    and it changes no other item.
    """
    sent = [dict(H1), dict(H3)]
    if blank == "absent":
        del sent[place][item]
    else:
        sent[place][item] = blank
    model_service.reply = reply_with(sent)

    _summary, workspace = start_one_run(project)

    wanted = [dict(H1), dict(H3)]
    wanted[place][item] = NOT_REPORTED
    assert len(model_service.requests) == 1
    assert summary_file(workspace)["hypotheses"] == wanted
    assert summary_file(workspace)["hypotheses_note"] == ""


@pytest.mark.parametrize(("sent", "kept"), [
    ("absent", [NOT_REPORTED]),
    (None, [NOT_REPORTED]),
    ([], [NOT_REPORTED]),
    (["  ", ""], [NOT_REPORTED]),
    ("turnout (M3)", ["turnout (M3)"]),
    (["turnout (M3)", " "], ["turnout (M3)"]),
])
def test_outcomes_that_the_model_left_out_are_marked_not_reported(
    project, model_service, sent, kept,
):
    """The outcomes of a hypothesis are a list, and the same rule holds for it.

    A list with no outcome in it becomes ["not reported"].  A single outcome
    sent as text, and not as a list, is kept as a list of one.
    """
    entry = dict(H2)
    if sent == "absent":
        del entry["outcomes"]
    else:
        entry["outcomes"] = sent
    model_service.reply = reply_with([H1, entry])

    _summary, workspace = start_one_run(project)

    assert len(model_service.requests) == 1
    assert summary_file(workspace)["hypotheses"] == [H1, {**H2, "outcomes": kept}]


def test_small_departures_from_the_form_do_not_cost_the_summary(project, model_service):
    """A number for the level, a null label and a key of the model's own.

    A model service that does not enforce the form may send 0.05 as a number,
    null for a label that the plan does not give, and a key that the tool never
    asked for.  None of these is a reason to lose the hypothesis.  The tool
    keeps the number as the text "0.05" and drops the extra key.
    """
    entry = {**H1, "significance_level": 0.05, "label": None, "confidence": "high"}
    model_service.reply = reply_with([entry, H3])

    _summary, workspace = start_one_run(project)

    assert len(model_service.requests) == 1
    assert summary_file(workspace)["hypotheses"] == [{**H1, "label": ""}, H3]


# ---- What the list of hypotheses does not change -----------------------------------


def test_hypotheses_do_not_stand_in_for_the_analyses(project, model_service):
    """A reply with hypotheses, no analysis, and no reason is still refused.

    The summary must hold an analysis or say why it holds none.  A list of
    hypotheses is neither.  The tool asks again, and each time it sends the
    same form, with the list of hypotheses in it.
    """
    model_service.reply = reply_with([H1], estimands=(), left_out=())

    summary, workspace = start_one_run(project)

    assert len(model_service.requests) > 1
    assert summary is None
    assert not (workspace / "work" / "analysis_spec.json").exists()
    forms = [r["response_format"]["json_schema"]["schema"] for r in model_service.requests]
    assert all(form == forms[0] for form in forms)
    assert "hypotheses" in forms[0]["properties"]


def test_a_summary_saved_before_this_change_can_still_be_read(tmp_path):
    """A run that finished earlier left a summary with no list of hypotheses.

    Reading it must not fail.  It reads as "no list reported", because nobody
    asked that model for the plan's hypotheses, and not as "the plan states
    none".
    """
    work = tmp_path / "work"
    work.mkdir()
    (work / "analysis_spec.json").write_text(json.dumps(
        {"primary_outcome": "m1", "estimands": [VOTED], "analyses_left_out": []},
    ))

    old = load_spec(tmp_path)

    assert old.hypotheses is None
    assert old.hypotheses_note != ""
