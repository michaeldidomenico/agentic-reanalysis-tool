"""Tests of which results the tool accepts from a run that leaves an analysis out.

Until now an agent had to return at least one result: the tool marked a run with
no result as rejected.  So an agent that found that the data do not allow an
analysis could only run a different analysis, or fail.

The design, as Jake Bowers stated it: a run with no analysis is acceptable as long
as it has a good explanation.  His examples: no column for a variable; a
stratified design with no column for the strata or blocks; a constant outcome or
treatment; too much missing data; duplicate IDs.

An agent writes `output/results.json`.  It may now hold two lists: the results,
and the analyses that the agent left out, each with a reason.  These tests check
what the tool does with that file.  The tool cannot check that a reason is true.
The tests in test_agents_match_columns.py check what the agent is told to put in
a reason.

No test uses the network or starts a real agent: the program `true` stands in for
OpenCode and does nothing.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from reanalysis_tool.opencode_runner import run_opencode

DOES_NOTHING = shutil.which("true")
# Without it `run_opencode` would look for the real OpenCode and start it.
assert DOES_NOTHING, "these tests need the program `true`"
# After an agent stops, the tool waits until the run folder is quiet, which takes
# two seconds.  The stand-in writes nothing, so these tests do not wait.
NO_WAIT = {"settle_timeout": 0}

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
NO_BLOCKS = {
    "analysis": "H3: effect of the information on turnout, within blocks",
    "reason": "The plan assigns treatment within blocks, and no column records the blocks.",
}



def run_with_results(tmp_path: Path, written, **settings) -> tuple[dict, Path]:
    """Judge a run whose agent wrote *written* to output/results.json.

    Returns what `run_opencode` returns, and the folder of the run.
    """
    workspace = tmp_path / "run_0001"
    (workspace / "output").mkdir(parents=True)
    (workspace / "output" / "results.json").write_text(json.dumps(written))
    judged = run_opencode(
        workspace, None, opencode_bin=DOES_NOTHING, timeout=10, **NO_WAIT,
        **settings,
    )
    return judged, workspace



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
    for name in ("run_result.json", "results.json"):
        kept = json.loads((workspace / "output" / name).read_text())
        assert kept["analyses_left_out"] == [TREATMENT_CONSTANT]
        assert kept["validation_status"] == "accepted"


def test_a_run_may_write_only_the_list_of_what_it_left_out(tmp_path):
    """An agent with no result may leave the empty list of results out."""
    judged, _ = run_with_results(tmp_path, {"analyses_left_out": [TREATMENT_CONSTANT]})
    assert judged["validation_status"] == "accepted"
    assert judged["primary_results"] == []
    assert judged["analyses_left_out"] == [TREATMENT_CONSTANT]


def test_a_run_may_report_one_analysis_and_leave_out_another(tmp_path):
    """One missing column should cost one analysis, not the run."""
    judged, _ = run_with_results(
        tmp_path,
        {"primary_results": [TURNOUT],
         "analyses_left_out": [NO_COLUMN_FOR_EQ13, NO_BLOCKS]},
    )
    assert judged["validation_status"] == "accepted"
    assert [result["outcome"] for result in judged["primary_results"]] == ["m1"]
    assert judged["analyses_left_out"] == [NO_COLUMN_FOR_EQ13, NO_BLOCKS]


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
    pytest.param({"primary_results": [], "analyses_left_out": [{}]}, id="an empty entry"),
    pytest.param(
        {"primary_results": [],
         "analyses_left_out": [{"analysis": TREATMENT_CONSTANT["analysis"], "reason": None}]},
        id="a reason of null",
    ),
    pytest.param(
        {"primary_results": [],
         "analyses_left_out": [{"analysis": TREATMENT_CONSTANT["analysis"], "reason": 0}]},
        id="a number in place of a reason",
    ),
    pytest.param(
        {"primary_results": [], "analyses_left_out": TREATMENT_CONSTANT},
        id="one entry in place of a list",
    ),
    pytest.param(
        {"primary_results": [dict(TURNOUT, standard_error=0.0)],
         "analyses_left_out": [NO_COLUMN_FOR_EQ13]},
        id="a reason for one analysis and a faulty result for another",
    ),
])
def test_a_run_with_no_result_and_no_reason_is_rejected(tmp_path, written):
    """A run with nothing in it is acceptable only with an explanation.

    Without one, nobody could tell an agent's finding from an agent that gave up.
    The tool rejects such a run, as it did before this change.  It also rejects
    a run whose every result is faulty, whatever the run left out: the reason for
    leaving out H10 does not explain a standard error of zero for H1.
    """
    judged, _ = run_with_results(tmp_path, written)
    assert judged["validation_status"] == "rejected"
    assert judged["primary_results"] == []
    assert not judged.get("analyses_left_out")
    # The researcher is told why.
    assert judged["error"]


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


def test_a_list_that_is_not_a_list_leaves_a_record(tmp_path):
    """A good result is kept, and the unusable list is named among what was dropped."""
    judged, _ = run_with_results(
        tmp_path, {"primary_results": [TURNOUT], "analyses_left_out": "H10 has no column"},
    )
    assert judged["validation_status"] == "accepted"
    assert judged["analyses_left_out"] == []
    assert any("analyses_left_out" in note for note in judged["dropped_results"])


def test_results_in_the_old_form_are_still_accepted(tmp_path):
    """An agent that left nothing out may still write a bare array of results."""
    judged, _ = run_with_results(tmp_path, [TURNOUT])
    assert judged["validation_status"] == "accepted"
    assert len(judged["primary_results"]) == 1
    assert judged["analyses_left_out"] == []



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
            config=settings, **NO_WAIT,
        )
    assert judged["validation_status"] == "accepted"
    assert asked == [[NO_COLUMN_FOR_EQ13]]


def test_a_run_with_no_result_still_has_its_code_checked(tmp_path):
    """A reason does not excuse the run from the comparison with the plan.

    The agent wrote code and no result.  The stand-in for the model that checks
    the code finds a contradiction, and the run is rejected like any other.
    """
    def fake_check(plan_text, code_str, model, **settings):
        return {"conforms": False, "violations": ["dropped the plan's exclusion"],
                "reasoning": "", "skipped": False}

    workspace = tmp_path / "run_0001"
    (workspace / "output").mkdir(parents=True)
    (workspace / "plan_text.md").write_text("H1.")
    (workspace / "output" / "generated_code.py").write_text("print('nothing run')\n")
    (workspace / "output" / "results.json").write_text(json.dumps(
        {"primary_results": [], "analyses_left_out": [TREATMENT_CONSTANT]},
    ))
    settings = SimpleNamespace(llm=SimpleNamespace(
        plan_model="any", conformance_model=None,
        base_url="https://example.invalid/v1", api_key_env="MADE_UP_KEY",
    ))
    with patch("reanalysis_tool.conformance.check_conformance", fake_check):
        judged = run_opencode(
            workspace, None, opencode_bin=DOES_NOTHING, timeout=10,
            config=settings, **NO_WAIT,
        )
    assert judged["validation_status"] == "rejected"
    assert "Plan conformance failed" in judged["error"]
    # The scan of the code for unsafe calls ran too.
    assert "security_issues" in judged
