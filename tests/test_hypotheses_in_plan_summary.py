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

- the hypothesis tested, in full detail and in the plan's words: that the ATE
  is zero, that the ATT is zero, that the ATE is 5, that no unit would have
  shown any change (the sharp null hypothesis of no effects), or a set of
  hypothesized effects that a researcher tests and inverts to make a confidence
  interval.  The tool does not sort these into kinds: the plan decides;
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
    statistic, and its test is inverted to make a confidence set.  For H2 the model wrote "not stated"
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


@pytest.mark.parametrize(("hypotheses", "estimands"), [
    ([H1, H10], (VOTED,)),  # the analysis of H1 goes ahead
    ([H10], ()),            # no analysis can be done
    ([], ()),               # no analysis can be done, and the plan states no hypothesis
])
def test_a_hypothesis_is_kept_when_its_analysis_is_left_out(
    project, model_service, hypotheses, estimands,
):
    """The plan states H10, and the data have no column for its outcome.

    The hypothesis is part of the plan whether or not these data allow the test.
    A reader of the summary should see H10 among the hypotheses and, beside it,
    that its analysis was left out.  That holds when no analysis at all can be
    done.  An empty list stays an empty list then, and does not become "no list".
    """
    model_service.reply = reply_with(hypotheses, estimands, left_out=(NO_COLUMN_FOR_EQ13,))

    summary, workspace = start_one_run(project)

    assert len(model_service.requests) == 1
    assert summary is not None
    kept = summary_file(workspace)
    assert kept["hypotheses"] == hypotheses
    assert kept["analyses_left_out"] == [NO_COLUMN_FOR_EQ13]
    assert len(kept["estimands"]) == len(estimands)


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


# ---- What the list of hypotheses does not change -----------------------------------


def test_hypotheses_do_not_stand_in_for_the_analyses(project, model_service):
    """A reply with hypotheses, no analysis, and no reason is still refused.

    The summary must hold an analysis or say why it holds none.  A list of
    hypotheses is neither.
    """
    model_service.reply = reply_with([H1], estimands=(), left_out=())

    summary, workspace = start_one_run(project)

    assert len(model_service.requests) > 1
    assert summary is None
    assert not (workspace / "work" / "analysis_spec.json").exists()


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
