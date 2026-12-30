"""Tests of how an agent matches columns to the plan, and of a run that leaves an analysis out.

Each agent analyzes the data on its own.  Until now its instructions said to use
the column names of the plan summary exactly, and they said nothing about what a
column must look like to be the plan's variable.  An agent also had to return at
least one result: the tool marked a run with no result as rejected.  So an agent
that found no column for an outcome could only choose a column that measures
something else, or fail.

The design, as Jake Bowers stated it:

1. A researcher may supply files that say which column is which variable of the
   plan.  The agent uses them first.
2. Without such files, the agent looks for the best column.  A similar name is not
   enough: a good analyst also checks the values and their distribution.  If the
   plan says that a variable is binary and the closest column by name is not
   binary, the agent thinks, decides, and records its decision.
3. The agent may decide that an analysis cannot be done, and says why.  A run with
   no analysis is acceptable as long as it has a good explanation.  His examples:
   no column for a variable; a stratified design with no column for the strata or
   blocks; a constant outcome or treatment; too much missing data; duplicate IDs.

No test can show that an agent obeys its instructions.  These tests check what the
agent is told, and what the model that compares the agent's code with the plan is
told.  The tests in test_runs_that_leave_analyses_out.py check which results the
tool accepts.  No test uses the network.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from openai.resources.chat.completions import Completions

from reanalysis_tool.conformance import check_conformance, conformance_prompt
from reanalysis_tool.opencode_runner import _build_run_prompt
from reanalysis_tool.orchestrator import TASK_INSTRUCTIONS

NO_COLUMN_FOR_EQ13 = {
    "analysis": "H10: effect of the information on the answer to question Eq13",
    "reason": "No column of the data holds the answers to Eq13.",
}


def one_line(text: str) -> str:
    """The text with each run of spaces and line breaks made one space."""
    return " ".join(text.split())



# ---- What the agent is told ---------------------------------------------------


def test_agent_is_told_how_to_match_columns_to_the_plan():
    """The three steps of matching must each be in TASK.md.

    The phrases below are the fewest that carry the design.  Unlike the model
    that writes the plan summary, an agent reads the whole data, so it is told to
    look at the values there and not at a sample.
    """
    told = one_line(TASK_INSTRUCTIONS)
    # 1. The researcher's files come first.
    assert "first use the files in `input/metadata/`" in told
    # 2. A similar name is not enough.  The agent looks at the values.
    assert "A similar name is a reason to consider a column, not a reason to choose it" in told
    assert "and the plan does not name the column" in told
    assert "Look at the column's values in the whole data" in told
    assert "If the plan describes a binary variable and the column is not binary" in told
    assert "Record each such choice and its reason in `work/DECISIONS.md`" in told


def test_agent_is_not_told_to_take_the_summary_s_columns_as_given():
    """The plan summary is one model's reading, and it has named a wrong column.

    The old rule said that every column of the summary "MUST appear in your code
    with that EXACT name".  With that rule an agent handed the column m13 for
    question Eq13 had to use it.  The agent is now told to check the summary's
    columns as it checks its own.
    """
    told = one_line(TASK_INSTRUCTIONS)
    assert "MUST appear in your code" not in told
    assert "check each of them in the same way before you use it" in told
    # An agent must still not make up a column.
    assert "Do NOT invent columns" in told


def test_agent_is_told_when_an_analysis_cannot_be_done_and_where_to_say_so():
    """Each of Jake's examples is a reason that the agent may give.

    The agent reads the whole data, so it can see a constant column, the share
    of missing values and a repeated ID.  How much missing data is too much is
    the agent's own judgment, like its other choices.  The agent must not put
    another column in the place of a missing one.
    """
    told = one_line(TASK_INSTRUCTIONS)
    assert "Do not run an analysis that the data do not allow" in told
    for reason in (
        "no column for the outcome",
        "no column for the treatment",
        "blocks or strata",
        "the outcome or the treatment is constant",
        "too much of the data is missing",
        "repeated IDs",
    ):
        assert reason in told
    assert "Do not put a column that measures something else in its place" in told
    assert "`analyses_left_out`" in told
    # A reason must be one that a reader can check.  Otherwise "too much is
    # missing" is an easy way out of a hard analysis.
    assert "If the plan says how to treat missing data, follow the plan" in told
    assert "Say how much is missing and why that is too much" in told
    assert "Give the numbers that support the reason" in told
    assert "compute them in `output/generated_code.py`" in told
    assert "A difficult analysis is not an analysis that the data do not allow" in told
    # The summary's own list is to be checked, not copied.
    assert "may list analyses that it left out" in told


@pytest.mark.parametrize("has_summary", [True, False])
def test_the_prompt_that_starts_the_agent_names_the_form_of_the_results(tmp_path, has_summary):
    """The agent reads the short prompt first and TASK.md second.

    The prompt said that results.json is "a JSON array of result objects".  An
    agent that stops reading there has no place to list an analysis left out.
    The prompt may still say that a bare array is accepted, because it is.
    """
    prompt = one_line(_build_run_prompt(tmp_path, has_summary))
    assert "`primary_results`" in prompt
    assert "`analyses_left_out`" in prompt
    assert "primary_results" in TASK_INSTRUCTIONS


def test_no_old_sentence_contradicts_the_new_ones():
    """TASK.md had three sentences that the new rules contradict.

    Two said that results.json is a JSON array, which has no place for an
    analysis left out.  One told the agent to "relax the filter" when a column
    becomes constant after the plan's exclusions.  That keeps the analysis by
    breaking the plan.  The agent now leaves the analysis out.
    """
    told = one_line(TASK_INSTRUCTIONS)
    assert "JSON array of result objects" not in told
    assert "as a valid JSON array" not in told
    assert "relax the filter" not in told



# ---- What the model that checks the code against the plan is told ----------------


def test_the_plan_check_is_told_which_analyses_the_agent_left_out():
    """After a run, a model compares the agent's code with the plan.

    The plan requires H10.  Code that leaves H10 out contradicts the plan, unless
    the model knows that the data have no column for it.  So the model is told
    which analyses the agent left out and why, and that an analysis left out for
    a fault of the data is not a contradiction.  The model sees the plan and
    the code and never the data, so it cannot tell whether the reason is true.
    It can tell whether the reason is a fault of the data at all.
    """
    asked = one_line(conformance_prompt("the plan", "the code", [NO_COLUMN_FOR_EQ13]))
    assert NO_COLUMN_FOR_EQ13["analysis"] in asked
    assert NO_COLUMN_FOR_EQ13["reason"] in asked
    assert "is not a contradiction of the plan" in asked
    assert "unless the reason given is not a fault of the data" in asked
    # The rules that the model already had are still there.
    assert "Report a violation ONLY when the plan is explicit" in asked
    assert "whatever the reason" not in asked


def test_the_plan_check_says_nothing_of_this_when_nothing_was_left_out():
    """Most runs leave nothing out, and their check gets no new section or rule."""
    assert conformance_prompt("the plan", "the code", []) == conformance_prompt(
        "the plan", "the code",
    )
    plain = one_line(conformance_prompt("the plan", "the code"))
    assert "left out" not in plain
    assert "Report a violation ONLY when the plan is explicit" in plain
    assert "The code MAY omit analyses the plan does not clearly require" in plain


def test_the_plan_check_sends_the_list_to_the_model(monkeypatch):
    """The list must be in the request, not only in the function that builds it.

    The stand-in for the model service keeps the request that `check_conformance`
    sends.
    """
    sent = []

    def fake_create(self, **kwargs):
        sent.append(kwargs["messages"])
        reply = '{"conforms": true, "violations": [], "reasoning": ""}'
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply))])

    monkeypatch.setattr(Completions, "create", fake_create)
    audit = check_conformance(
        "the plan", "the code", "any-model", api_key="made-up-key",
        analyses_left_out=[NO_COLUMN_FOR_EQ13],
    )
    assert audit["skipped"] is False
    assert len(sent) == 1
    assert NO_COLUMN_FOR_EQ13["reason"] in sent[0][-1]["content"]
