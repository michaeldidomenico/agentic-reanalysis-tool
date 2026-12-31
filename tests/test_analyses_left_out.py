"""Tests of a plan summary that leaves out an analysis and says why.

Before the runs, the tool asks a model to summarize the plan.  Until now the
summary had to hold at least one analysis, and each analysis had to name a column
for its outcome.  So a model that found no column for the only outcome of a plan
had three choices: name a column that measures something else, give a blank name,
or return a summary that the tool refused.

The design, as Jake Bowers stated it: a summary may leave out an analysis, and it
may hold no analysis at all, as long as it explains why.  His examples of a good
explanation:

- no column of the data is the plan's outcome or treatment;
- the design is stratified, and no column records the strata or blocks;
- the outcome or the treatment is constant;
- too much of the data is missing;
- other faults of the data, such as duplicate IDs.

The model that writes the summary sees the name, type and some values of each
column, computed from the first 10 rows of each data file and a random sample of
1000 of the others.  It also sees two numbers for each column that the tool
computes from every row: how many distinct values the column has, and in how
many rows it has no value.  It can therefore see that a column is absent, and
whether a column has the same value in every row.  It never sees whether an ID
is repeated.  The model is told to leave an analysis out when a column that the
analysis needs is absent, and these tests cover that: the first two of the
examples above.  test_rows_used_sent_to_model.py covers what the model is told
about the two numbers.  The agents read the whole data.  Their part, and what
the tool does when an agent reports that an analysis cannot be done, is a later
change.

No test can show that a model obeys its instructions.  These tests check what the
model is told, which replies the tool accepts, and what the agents are handed.
The replies are made up.  No test uses the network.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner
from openai.resources.chat.completions import Completions

from reanalysis_tool.cli import main
from reanalysis_tool.config import load_config
from reanalysis_tool.orchestrator import run_with_agents

DATA = "m1,m13,treat\n1,2,0\n0,1,1\n"

VOTED = {"outcome_column": "m1", "treatment_column": "treat", "model_family": "OLS"}
NO_COLUMN_FOR_EQ13 = {
    "analysis": "H10: effect of the information on the answer to question Eq13",
    "reason": "No column of the data holds the answers to Eq13.",
}
NO_BLOCKS = {
    "analysis": "H1: effect of the information on turnout, within blocks",
    "reason": "The plan assigns treatment within blocks, and no column records the blocks.",
}


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A new project with one data file and a made-up key."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "made-up-key")
    folder = tmp_path / "project"
    outcome = CliRunner().invoke(main, ["init", "--path", str(folder)])
    assert outcome.exit_code == 0, outcome.output
    (folder / "input" / "raw_data" / "data.csv").write_text(DATA)
    return folder


@pytest.fixture
def model_service(monkeypatch):
    """Stand in for the model service.

    `model_service.reply` is the summary that the made-up model returns, as a
    Python dict.  `model_service.requests` keeps what the tool sent each time.
    """
    service = SimpleNamespace(reply={}, requests=[])

    def fake_create(self, **kwargs):
        service.requests.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(content=json.dumps(service.reply)),
            )],
            usage={},
        )

    monkeypatch.setattr(Completions, "create", fake_create)
    return service


def start_one_run(project: Path):
    """Call `run_with_agents`, as `reanalysis run` does, with one made-up agent.

    Returns the plan summary that the agent was handed, or None if it got none,
    and the folder of the run.
    """
    handed = []

    def agent(run_dir, summary):
        handed.append(summary)
        return {"validation_status": "accepted"}

    workspace = project / "ai_work" / "runs" / "run_0001"
    run_with_agents(load_config(project / "config.yaml"), [workspace], ["any"], agent)
    assert len(handed) == 1
    return handed[0], workspace


def summary_file(workspace: Path) -> dict:
    """The summary as the agent finds it in its own folder."""
    return json.loads((workspace / "work" / "analysis_spec.json").read_text())


def test_a_summary_with_no_analysis_and_a_reason_is_accepted(project, model_service):
    """The plan's only outcome has no column, and the model says so.

    The tool takes the first reply: it does not ask again, as it does after a
    reply that it refuses.  The agent is handed the summary, and the explanation
    is in the file that the agent reads.
    """
    model_service.reply = {
        "primary_outcome": "",
        "estimands": [],
        "analyses_left_out": [NO_COLUMN_FOR_EQ13],
    }
    summary, workspace = start_one_run(project)
    assert len(model_service.requests) == 1
    assert summary is not None
    assert len(summary.estimands) == 0
    assert len(summary.analyses_left_out) == 1
    assert summary_file(workspace)["analyses_left_out"] == [NO_COLUMN_FOR_EQ13]
    assert summary_file(workspace)["estimands"] == []


def test_a_summary_may_keep_one_analysis_and_leave_out_another(project, model_service):
    """Most plans have several analyses, and one missing column should cost only one.

    The analysis that can be done stays in the summary.  The two that cannot be
    done are listed with their reasons, in the order in which the model gave them.
    What the model wrote in decision_notes also reaches the agent, whatever it
    is.  The note below is made up.
    """
    note = "treat is 0 in every sampled row. Check the whole file."
    model_service.reply = {
        "primary_outcome": "m1",
        "estimands": [VOTED],
        "analyses_left_out": [NO_BLOCKS, NO_COLUMN_FOR_EQ13],
        "decision_notes": [note],
    }
    summary, workspace = start_one_run(project)
    assert [analysis.outcome_column for analysis in summary.estimands] == ["m1"]
    assert summary.primary_outcome == "m1"
    left_out = summary_file(workspace)["analyses_left_out"]
    assert left_out == [NO_BLOCKS, NO_COLUMN_FOR_EQ13]
    assert summary_file(workspace)["decision_notes"] == [note]


@pytest.mark.parametrize("reply", [
    pytest.param(
        {"primary_outcome": "", "estimands": [], "analyses_left_out": []},
        id="nothing left out",
    ),
    pytest.param(
        {"primary_outcome": "", "estimands": []},
        id="no list of what was left out",
    ),
    pytest.param(
        {"primary_outcome": "", "estimands": [],
         "analyses_left_out": [{"analysis": NO_BLOCKS["analysis"], "reason": "  "}]},
        id="a blank reason",
    ),
    pytest.param(
        {"primary_outcome": "", "estimands": [],
         "analyses_left_out": [{"analysis": "", "reason": NO_BLOCKS["reason"]}]},
        id="a reason for no named analysis",
    ),
    pytest.param(
        {"primary_outcome": "", "estimands": [],
         "analyses_left_out": [{"analysis": NO_BLOCKS["analysis"]}]},
        id="no reason",
    ),
    pytest.param(
        {"primary_outcome": "", "estimands": [],
         "analyses_left_out": [{"analysis": "   ", "reason": NO_BLOCKS["reason"]}]},
        id="a reason for an analysis named by spaces",
    ),
    pytest.param(
        {"primary_outcome": "", "estimands": [],
         "analyses_left_out": [NO_COLUMN_FOR_EQ13,
                               {"analysis": NO_BLOCKS["analysis"], "reason": " "}]},
        id="one good reason and one blank reason",
    ),
    pytest.param(
        {"primary_outcome": "m1", "estimands": [VOTED],
         "analyses_left_out": [{"analysis": NO_BLOCKS["analysis"], "reason": " "}]},
        id="one analysis kept and a blank reason",
    ),
])
def test_an_analysis_left_out_without_a_reason_is_refused(project, model_service, reply):
    """Each analysis that is left out needs a name and an explanation.

    A summary that holds nothing and explains nothing tells the agents nothing.
    The same holds for one entry among several: every entry needs both parts,
    whether or not the summary keeps another analysis.  The tool treats such a
    reply as it treats any reply that it cannot use: it asks again, and the agent
    then works from the plan alone.
    """
    model_service.reply = reply
    summary, workspace = start_one_run(project)
    assert summary is None
    assert len(model_service.requests) > 1
    assert not (workspace / "work" / "analysis_spec.json").exists()


def test_a_summary_in_the_old_form_is_still_accepted(project, model_service):
    """A model that leaves nothing out need not say so.

    Some model services do not enforce the form that the tool sends.  A reply
    with one analysis and no list of analyses left out is a complete summary.
    """
    model_service.reply = {"primary_outcome": "m1", "estimands": [VOTED]}
    summary, workspace = start_one_run(project)
    assert len(model_service.requests) == 1
    assert summary.analyses_left_out == []
    assert summary_file(workspace)["analyses_left_out"] == []


def test_an_analysis_needs_a_column_for_its_outcome(project, model_service):
    """An analysis with a blank outcome is neither done nor explained.

    Before this change a model with no column for an outcome could return a blank
    name, and the tool accepted it.  The model now has a place to say that it
    left the analysis out, so a blank name is refused.  The tool refuses the
    whole reply.  If it dropped the blank analysis and kept the other, nothing
    would record that an analysis of the plan went missing.
    """
    model_service.reply = {
        "primary_outcome": "m1",
        "estimands": [VOTED, {"outcome_column": " ", "model_family": "OLS"}],
    }
    summary, _ = start_one_run(project)
    assert summary is None


def test_the_form_sent_to_the_model_service_allows_an_empty_summary(project, model_service):
    """Many model services force the reply into the form that the tool sends.

    If that form demanded one analysis, such a service would make the model
    invent one, whatever the instructions said.  So the form must allow an empty
    list of analyses, and it must demand, for each analysis left out, which
    analysis it is and why.
    """
    model_service.reply = {"primary_outcome": "m1", "estimands": [VOTED]}
    start_one_run(project)
    form = model_service.requests[0]["response_format"]["json_schema"]["schema"]
    assert form["properties"]["estimands"].get("minItems", 0) == 0
    assert "analyses_left_out" in form["required"]
    # Most plans leave nothing out, so that list may be empty too.
    assert form["properties"]["analyses_left_out"].get("minItems", 0) == 0
    entry = form["properties"]["analyses_left_out"]["items"]
    assert sorted(entry["required"]) == ["analysis", "reason"]
    assert entry["properties"]["analysis"]["type"] == "string"
    assert entry["properties"]["reason"]["type"] == "string"


def test_the_model_is_told_when_to_leave_an_analysis_out(project, model_service):
    """The instructions must say what to leave out, where to say so, and what not to judge.

    The phrases below are the fewest that carry the design.  For a file of more
    than 1010 rows the sample values of a column come from 1010 of the rows.  A
    treatment that few units received can be constant in those rows and vary in
    the whole file.  So the summary also gives, for each column, two numbers
    computed from every row, and the model must use those to decide whether a
    column has the same value in every row.

    The last phrases are about a column that holds one value in some rows and
    nothing in the others.  An earlier text said that the empty rows may be the
    column's second value, and told the model not to leave an analysis out
    because of such a column.  Jake Bowers turned that around.  An empty cell
    in a treatment column is usually a missing value, so the model must not
    take it to record the control condition.  Unless the plan or a file that
    describes the data says that an empty cell records a second value, the
    column has only one known value, and rule 7 leaves the analysis out when
    it is the outcome or the treatment.  The reason must give both numbers, so
    that a reader can see that the column is not complete
    (test_rows_used_sent_to_model.py has all of rule 8).
    """
    model_service.reply = {"primary_outcome": "m1", "estimands": [VOTED]}
    start_one_run(project)
    messages = model_service.requests[0]["messages"]
    assert messages[0]["role"] == "system"
    told = " ".join(messages[0]["content"].split())
    # What to leave out, and where to say so.
    assert (
        'do not list it in the field named "estimands". '
        'List it in the field named "analyses_left_out" instead'
    ) in told
    assert "no column for the outcome" in told
    assert "no column for the treatment" in told
    assert ("The column that records the block or stratum of each unit in a blocked "
            "design is such a variable") in told
    # A summary with no analysis is allowed.
    assert 'If no analysis can be done, return an empty list for "estimands"' in told
    # What the model decides from that a column has the same value in every row.
    assert "two numbers that are computed from every row of the file" in told
    assert 'use "nunique_file" and "missing_rows_file", not the sample values' in told
    assert ('A column has the same value in every row when "nunique_file" is 1 and '
            '"missing_rows_file" is 0') in told
    # One value in some rows and nothing in the others: one known value, so rule 7 applies.
    assert "You do not know the value of the rows that hold nothing" in told
    assert ("The plan may say that an empty cell records a second value. A file that describes "
            "the data may say so too. If neither does, the column has only one known value. "
            "Rule 7 says what to do when the outcome or the treatment has the same value in "
            "every row. Do that for this column, and write both numbers in the reason that "
            "you give.") in told
    assert "Do not leave an analysis out because of such a column" not in told


def test_a_summary_that_explains_why_it_is_empty_is_not_called_a_fault():
    """After a run, the tool compares the agent's code with the summary.

    That comparison reports a summary with no analysis as a critical fault, and
    it should when the summary explains nothing.  A summary that says why no
    analysis can be done is the model's finding, not a fault of the run.
    """
    from reanalysis_tool.result_validator import audit_spec_vs_code

    unexplained = audit_spec_vs_code({"estimands": []}, "")
    assert any(finding.severity == "critical" for finding in unexplained)
    explained = audit_spec_vs_code(
        {"estimands": [], "analyses_left_out": [NO_COLUMN_FOR_EQ13]}, "",
    )
    assert not any(finding.severity == "critical" for finding in explained)
