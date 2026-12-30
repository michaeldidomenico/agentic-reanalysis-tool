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
agent is told, which results the tool accepts, and what the model that compares
the agent's code with the plan is told.  No test uses the network or starts a
real agent: the program `true` stands in for OpenCode and does nothing.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from reanalysis_tool.conformance import conformance_prompt
from reanalysis_tool.opencode_runner import _build_run_prompt, run_opencode
from reanalysis_tool.orchestrator import TASK_INSTRUCTIONS

DOES_NOTHING = shutil.which("true")

TURNOUT = {
    "outcome": "m1",
    "estimate": 0.04,
    "standard_error": 0.02,
    "p_value": 0.05,
    "n_analytic": 400,
    "confidence_interval": [0.0, 0.08],
    "model_summary": "OLS with HC2",
    "estimand": "H1: effect of the information on turnout",
    "decision_notes": [],
}
NO_COLUMN_FOR_EQ13 = {
    "analysis": "H10: effect of the information on the answer to question Eq13",
    "reason": "No column of the data holds the answers to Eq13.",
}
TREATMENT_CONSTANT = {
    "analysis": "H1: effect of the information on turnout",
    "reason": "The column treat is 0 in all 400 rows, so there is nothing to compare.",
}


def run_with_results(tmp_path: Path, written, **settings) -> tuple[dict, Path]:
    """Judge a run whose agent wrote *written* to output/results.json.

    Returns what `run_opencode` returns, and the folder of the run.
    """
    workspace = tmp_path / "run_0001"
    (workspace / "output").mkdir(parents=True)
    (workspace / "output" / "results.json").write_text(json.dumps(written))
    judged = run_opencode(
        workspace, None, opencode_bin=DOES_NOTHING, timeout=10, settle_stable_for=0.05,
        **settings,
    )
    return judged, workspace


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
    assert "Look at the column's values in the whole data" in told
    assert "If the plan describes a binary variable and the column is not binary" in told
    assert "Record each such choice and its reason in `work/DECISIONS.md`" in told
    assert "closest" not in told
    assert "nearest" not in told


def test_agent_is_not_told_to_take_the_summary_s_columns_as_given():
    """The plan summary is one model's reading, and it has named a wrong column.

    The old rule said that every column of the summary "MUST appear in your code
    with that EXACT name".  With that rule an agent handed the column m13 for
    question Eq13 had to use it.  The agent is now told to check the summary's
    columns as it checks its own.
    """
    told = one_line(TASK_INSTRUCTIONS)
    assert "MUST appear in your code with that EXACT name" not in told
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
    # The summary's own list is to be checked, not copied.
    assert "may list analyses that it left out" in told


@pytest.mark.parametrize("has_summary", [True, False])
def test_the_prompt_that_starts_the_agent_names_the_form_of_the_results(tmp_path, has_summary):
    """The agent reads the short prompt first and TASK.md second.

    The prompt said that results.json is "a JSON array of result objects".  An
    agent that stops reading there has no place to list an analysis left out.
    """
    prompt = one_line(_build_run_prompt(tmp_path, has_summary))
    assert "`primary_results`" in prompt
    assert "`analyses_left_out`" in prompt
    assert "a JSON array of result objects" not in prompt
    assert "primary_results" in TASK_INSTRUCTIONS


# ---- Which results the tool accepts ---------------------------------------------


def test_a_run_with_no_result_and_a_reason_is_accepted(tmp_path):
    """The treatment is constant, so the agent ran nothing and said why.

    The run is the agent's finding about the data, not a failure.  What the tool
    keeps for the report step holds the reason.
    """
    judged, workspace = run_with_results(
        tmp_path, {"primary_results": [], "analyses_left_out": [TREATMENT_CONSTANT]},
    )
    assert judged["validation_status"] == "accepted"
    assert judged["error"] is None
    assert judged["primary_results"] == []
    assert judged["analyses_left_out"] == [TREATMENT_CONSTANT]
    kept = json.loads((workspace / "output" / "run_result.json").read_text())
    assert kept["analyses_left_out"] == [TREATMENT_CONSTANT]
    assert kept["validation_status"] == "accepted"


def test_a_run_may_report_one_analysis_and_leave_out_another(tmp_path):
    """One missing column should cost one analysis, not the run."""
    judged, _ = run_with_results(
        tmp_path,
        {"primary_results": [TURNOUT],
         "analyses_left_out": [TREATMENT_CONSTANT, NO_COLUMN_FOR_EQ13]},
    )
    assert judged["validation_status"] == "accepted"
    assert [result["outcome"] for result in judged["primary_results"]] == ["m1"]
    assert judged["analyses_left_out"] == [TREATMENT_CONSTANT, NO_COLUMN_FOR_EQ13]


@pytest.mark.parametrize("written", [
    pytest.param({"primary_results": [], "analyses_left_out": []}, id="nothing left out"),
    pytest.param({"primary_results": []}, id="no list of what was left out"),
    pytest.param([], id="an empty array"),
    pytest.param(
        {"primary_results": [],
         "analyses_left_out": [{"analysis": TREATMENT_CONSTANT["analysis"], "reason": " "}]},
        id="a blank reason",
    ),
    pytest.param(
        {"primary_results": [],
         "analyses_left_out": [{"analysis": "  ", "reason": TREATMENT_CONSTANT["reason"]}]},
        id="a reason for no named analysis",
    ),
    pytest.param(
        {"primary_results": [], "analyses_left_out": ["the data are bad"]},
        id="an entry that is not an analysis with a reason",
    ),
    pytest.param(
        {"primary_results": [], "analyses_left_out": "the data are bad"},
        id="a sentence in place of a list",
    ),
])
def test_a_run_with_no_result_and_no_reason_is_rejected(tmp_path, written):
    """A run with nothing in it is acceptable only with an explanation.

    Without one, nobody could tell an agent's finding from an agent that gave up.
    The tool rejects such a run, as it did before this change.
    """
    judged, _ = run_with_results(tmp_path, written)
    assert judged["validation_status"] == "rejected"
    assert judged["primary_results"] == []
    assert not judged.get("analyses_left_out")


def test_a_faulty_entry_does_not_cost_the_run_its_results(tmp_path):
    """The tool already keeps a run's good results when one result is malformed.

    It treats the list of analyses left out the same way.  The good entry is
    kept, and the faulty one is named among the things that the tool dropped, so
    that it does not vanish without a record.
    """
    judged, _ = run_with_results(
        tmp_path,
        {"primary_results": [TURNOUT],
         "analyses_left_out": [NO_COLUMN_FOR_EQ13, {"analysis": "H2", "reason": ""}]},
    )
    assert judged["validation_status"] == "accepted"
    assert len(judged["primary_results"]) == 1
    assert judged["analyses_left_out"] == [NO_COLUMN_FOR_EQ13]
    assert any("analyses_left_out" in note for note in judged["dropped_results"])


def test_results_in_the_old_form_are_still_accepted(tmp_path):
    """An agent that left nothing out may still write a bare array of results."""
    judged, _ = run_with_results(tmp_path, [TURNOUT])
    assert judged["validation_status"] == "accepted"
    assert len(judged["primary_results"]) == 1
    assert judged["analyses_left_out"] == []


# ---- What the model that checks the code against the plan is told ----------------


def test_the_plan_check_is_told_which_analyses_the_agent_left_out():
    """After a run, a model compares the agent's code with the plan.

    The plan requires H10.  Code that leaves H10 out contradicts the plan, unless
    the model knows that the data have no column for it.  So the model is told
    which analyses the agent left out and why, and that an analysis left out for
    a fault of the data is not a contradiction.  Whether the reason is believable
    remains the model's judgment.
    """
    asked = one_line(conformance_prompt("the plan", "the code", [NO_COLUMN_FOR_EQ13]))
    assert NO_COLUMN_FOR_EQ13["analysis"] in asked
    assert NO_COLUMN_FOR_EQ13["reason"] in asked
    assert "is not a contradiction of the plan" in asked
    assert "unless the reason is false or is not a fault of the data" in asked


def test_the_plan_check_is_unchanged_when_nothing_was_left_out():
    """Most runs leave nothing out, and their check must read as it did."""
    assert conformance_prompt("the plan", "the code", []) == conformance_prompt(
        "the plan", "the code",
    )
    assert "left out" not in conformance_prompt("the plan", "the code")


def test_the_run_hands_its_list_to_the_plan_check(tmp_path):
    """The list must travel from results.json to the model that checks the code.

    The stand-in for that model keeps what it was asked.
    """
    asked = []

    def fake_check(plan_text, code_str, model, **settings):
        asked.append(settings.get("analyses_left_out"))
        return {"conforms": True, "violations": [], "reasoning": "", "skipped": False}

    workspace = tmp_path / "run_0001"
    (workspace / "output").mkdir(parents=True)
    (workspace / "plan_text.md").write_text("H1 and H10.")
    (workspace / "output" / "generated_code.py").write_text("print('H1 only')\n")
    (workspace / "output" / "results.json").write_text(json.dumps(
        {"primary_results": [TURNOUT], "analyses_left_out": [NO_COLUMN_FOR_EQ13]},
    ))
    settings = SimpleNamespace(llm=SimpleNamespace(
        plan_model="any", conformance_model=None,
        base_url="https://example.invalid/v1", api_key_env="MADE_UP_KEY",
    ))
    with patch("reanalysis_tool.conformance.check_conformance", fake_check):
        judged = run_opencode(
            workspace, None, opencode_bin=DOES_NOTHING, timeout=10,
            settle_stable_for=0.05, config=settings,
        )
    assert judged["validation_status"] == "accepted"
    assert asked == [[NO_COLUMN_FOR_EQ13]]
