"""Tests that the plan summary records the plan's hypotheses and their planned tests.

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

Yokum and Bowers (2024) add a limit: a plan may or may not include hypothesis
statements, and a plan may be wholly exploratory.  So the summary records what
the plan says, and where the plan says nothing the summary says "not stated".
The tool's instructions give the model a default for the kind of model and for
the kind of standard error.  They must give no default for a test.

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
from reanalysis_tool.spec_generator import AnalysisSpec, load_spec

DATA = "m1,m3,treat\n1,2,0\n0,1,1\n"
NOT_STATED = "not stated"
# What the tool records about each hypothesis.
DETAILS = ("test", "sidedness", "significance_level", "multiple_testing_adjustment", "kind")

VOTED = {"outcome_column": "m1", "treatment_column": "treat", "model_family": "OLS"}

# The plan says everything about this hypothesis.
H1 = {
    "label": "H1",
    "statement": "Good news about the incumbent raises the share who vote for the incumbent.",
    "test": "t-test of the coefficient on treatment, with p-values from randomization inference",
    "sidedness": "one-sided, in the direction of a positive effect",
    "significance_level": "0.05",
    "multiple_testing_adjustment": "Benjamini-Hochberg across H1 to H4",
    "kind": "confirmatory",
}
# The plan states this hypothesis and says nothing about how to test it.
H2 = {
    "label": "",
    "statement": "Bad news about the incumbent lowers turnout.",
    "test": NOT_STATED,
    "sidedness": NOT_STATED,
    "significance_level": NOT_STATED,
    "multiple_testing_adjustment": NOT_STATED,
    "kind": NOT_STATED,
}
NO_COLUMN_FOR_EQ13 = {
    "analysis": "H10: effect of the information on the answer to question Eq13",
    "reason": "No column of the data holds the answers to Eq13.",
}
H10 = {
    "label": "H10",
    "statement": "The information changes the answer to question Eq13.",
    "test": "two-sample t-test",
    "sidedness": "two-sided",
    "significance_level": "0.05",
    "multiple_testing_adjustment": NOT_STATED,
    "kind": "exploratory",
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


def reply_with(hypotheses, estimands=(VOTED,), left_out=()):
    """A made-up reply of the model."""
    return {
        "primary_outcome": "m1" if estimands else "",
        "estimands": list(estimands),
        "analyses_left_out": list(left_out),
        "hypotheses": hypotheses,
    }


# ---- The hypotheses reach the agents ---------------------------------------------


def test_each_hypothesis_and_its_planned_test_reach_the_agent_s_folder(project, model_service):
    """The model reports two hypotheses.  The agent finds both, whole, in its file.

    For H1 the plan gives the test, the side, the level and the adjustment.  For
    the second hypothesis the plan gives none of them and no label.  The agent
    must be able to tell the two cases apart, and to tell which test belongs to
    which hypothesis.
    """
    model_service.reply = reply_with([H1, H2])

    summary, workspace = start_one_run(project)

    assert len(model_service.requests) == 1, "the tool refused the reply and asked again"
    assert summary is not None
    assert summary_file(workspace)["hypotheses"] == [H1, H2]
    # The file can be read back, as `reanalysis synthesize` reads it.
    assert [h.model_dump() for h in load_spec(workspace).hypotheses] == [H1, H2]


def test_a_hypothesis_is_kept_when_its_analysis_is_left_out(project, model_service):
    """The plan states H10, and the data have no column for its outcome.

    The hypothesis is part of the plan whether or not these data allow the test.
    A reader of the summary should see that the plan had a hypothesis H10, and
    beside it that its analysis was left out.
    """
    model_service.reply = reply_with([H10], estimands=(), left_out=(NO_COLUMN_FOR_EQ13,))

    summary, workspace = start_one_run(project)

    assert len(model_service.requests) == 1
    assert summary is not None
    kept = summary_file(workspace)
    assert kept["hypotheses"] == [H10]
    assert kept["analyses_left_out"] == [NO_COLUMN_FOR_EQ13]
    assert kept["estimands"] == []


def test_a_plan_with_no_hypothesis_gives_an_empty_list(project, model_service):
    """A wholly exploratory plan states no hypothesis, and the summary says so.

    Yokum and Bowers (2024) give the example of a plan that reads "This study is
    exploratory; there are no predictions".  The tool must accept the summary of
    such a plan at the first reply.
    """
    model_service.reply = reply_with([])

    summary, workspace = start_one_run(project)

    assert len(model_service.requests) == 1
    assert summary is not None
    assert summary_file(workspace)["hypotheses"] == []


# ---- Replies that the tool refuses or repairs ------------------------------------


def test_a_reply_that_says_nothing_about_hypotheses_is_refused(project, model_service):
    """An empty list means "the plan states none".  A missing list means nothing.

    A model that ignores the new instruction returns a reply with no list.  If
    the tool took that reply, the agent could not tell a plan with no hypothesis
    from a model that never looked.  So the tool asks again, as it does after
    any reply that it refuses, and hands the agent no summary if no reply is
    usable.
    """
    reply = reply_with([H1])
    del reply["hypotheses"]
    model_service.reply = reply

    summary, workspace = start_one_run(project)

    assert len(model_service.requests) == 3
    assert summary is None
    assert not (workspace / "work" / "analysis_spec.json").exists()


@pytest.mark.parametrize("statement", ["", "   ", None])
def test_a_hypothesis_with_no_statement_is_refused(project, model_service, statement):
    """An entry that states no hypothesis is not a hypothesis."""
    model_service.reply = reply_with([H1, {**H2, "statement": statement}])

    summary, _workspace = start_one_run(project)

    assert len(model_service.requests) == 3
    assert summary is None


@pytest.mark.parametrize("detail", DETAILS)
@pytest.mark.parametrize("blank", ["", "  ", None, "absent"])
def test_a_detail_that_the_model_left_blank_is_recorded_as_not_stated(
    project, model_service, detail, blank,
):
    """One hypothesis has a blank where the plan's test should be.

    The tool keeps the hypothesis, because the statement is the part that
    matters most.  It writes "not stated" in the blank place.  An agent that
    reads "" cannot tell whether to use a default, and "not stated" tells it that
    the choice is its own to make and to document.  The other details, and the
    other hypothesis, are unchanged.
    """
    faulty = {**H1, detail: blank}
    if blank == "absent":
        del faulty[detail]
    model_service.reply = reply_with([H10, faulty])

    _summary, workspace = start_one_run(project)

    assert len(model_service.requests) == 1
    assert summary_file(workspace)["hypotheses"] == [H10, {**H1, detail: NOT_STATED}]


def test_a_summary_saved_before_this_change_can_still_be_read(tmp_path):
    """`reanalysis synthesize` reads the summaries of runs that finished earlier.

    Such a file has no list of hypotheses.  Reading it must not fail.
    """
    work = tmp_path / "work"
    work.mkdir()
    (work / "analysis_spec.json").write_text(json.dumps(
        {"primary_outcome": "m1", "estimands": [VOTED], "analyses_left_out": []},
    ))

    assert load_spec(tmp_path).hypotheses == []


# ---- What the model is told ------------------------------------------------------


def form_sent(model_service) -> dict:
    """The form that the tool tells the model service to enforce on the reply."""
    return model_service.requests[0]["response_format"]["json_schema"]["schema"]


def test_the_form_sent_to_the_model_requires_the_list_and_every_detail(project, model_service):
    """A model service that enforces the form cannot then leave a part out.

    The form is written by hand, apart from the class that reads the reply.  The
    form forbids any key that it does not list.  If the two disagreed, a service
    that enforces the form would drop the part that the class expects.  So this
    test compares them key by key.
    """
    model_service.reply = reply_with([H1])
    start_one_run(project)

    form = form_sent(model_service)
    assert "hypotheses" in form["required"]
    listed = form["properties"]["hypotheses"]
    assert listed["type"] == "array"
    entry = listed["items"]
    assert entry["additionalProperties"] is False
    wanted = {"label", "statement", *DETAILS}
    assert set(entry["properties"]) == wanted
    assert set(entry["required"]) == wanted
    assert all(entry["properties"][key] == {"type": "string"} for key in wanted)
    # The class that reads the reply has the same parts, and no other.
    read_back = AnalysisSpec.model_validate(reply_with([H1])).hypotheses[0]
    assert set(read_back.model_dump()) == wanted


def instructions_sent(model_service) -> str:
    """The tool's instructions to the model, with each line break made a space."""
    (system,) = [m for m in model_service.requests[0]["messages"] if m["role"] == "system"]
    return " ".join(system["content"].split())


def test_the_model_is_told_to_record_each_hypothesis_and_how_the_plan_tests_it(
    project, model_service,
):
    """The instructions name the list, each of its parts, and what each part holds.

    This checks words, which is weaker than checking behaviour.  It guards
    against one thing: a form with a part that the instructions never explain.
    """
    model_service.reply = reply_with([H1])
    start_one_run(project)

    told = instructions_sent(model_service)
    for part in ("hypotheses", "label", "statement", *DETAILS):
        assert part in told, f"the instructions never name `{part}`"
    lowered = told.lower()
    for words in ("test statistic", "p-value", "one-sided", "two-sided", "significance level",
                  "confirmatory", "exploratory"):
        assert words in lowered, f"the instructions never mention: {words}"
    # An adjustment for several tests, by either of its usual names.
    assert "multiple" in lowered


def test_the_model_is_told_to_give_no_default_for_a_test(project, model_service):
    """Where the plan is silent the model writes "not stated" and supplies nothing.

    Rules 3 and 4 of the instructions give defaults: OLS, and HC2 standard
    errors.  A default for a test would be worse.  A summary that says
    "two-sided, 0.05" where the plan says nothing would present the tool's
    choice as the plan's commitment.  The same holds for the list itself: a plan
    with no hypothesis gets an empty list, and no hypothesis made from its
    outcomes.
    """
    model_service.reply = reply_with([H1])
    start_one_run(project)

    told = instructions_sent(model_service)
    assert f'"{NOT_STATED}"' in told
    lowered = told.lower()
    assert "only what the plan states" in lowered
    assert "do not supply a default" in lowered
    assert "empty list for hypotheses" in lowered
    assert "do not make a hypothesis" in lowered
