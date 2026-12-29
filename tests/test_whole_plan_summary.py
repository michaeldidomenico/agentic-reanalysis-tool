"""Tests that the models and the agents read the whole analysis plan.

Before the runs, the tool asks a model to summarize the plan, and every agent can
read that summary.  Plans often describe the estimator late.  In the Metaketa I plan
(56,645 characters) the instruction to use OLS comes after character 38,000.  A model
that saw only the beginning of that plan named logistic regression instead.

No test uses the network.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from click.testing import CliRunner
from openai.resources.chat.completions import Completions

from reanalysis_tool.cli import main
from reanalysis_tool.config import load_config
from reanalysis_tool.opencode_runner import _build_run_prompt
from reanalysis_tool.orchestrator import TASK_INSTRUCTIONS, run_with_agents
from reanalysis_tool.spec_generator import extract_analysis_spec

ESTIMATOR = "Estimate the effects with OLS and cluster by politician."

# About as long as the Metaketa I plan, with the estimator in the last sentence.
LONG_PLAN = "The study informs voters about their politicians.\n" * 1100 + ESTIMATOR

SUMMARY = (
    '{"primary_outcome": "y",'
    ' "estimands": [{"outcome_column": "y", "model_family": "OLS"}]}'
)


@pytest.fixture
def config(tmp_path, monkeypatch):
    """A new project with one small data file and a made-up key."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "made-up-key")
    project = tmp_path / "project"
    outcome = CliRunner().invoke(main, ["init", "--path", str(project)])
    assert outcome.exit_code == 0, outcome.output
    (project / "input" / "raw_data" / "data.csv").write_text("y,z\n1,0\n0,1\n")
    return load_config(project / "config.yaml")


def test_model_is_sent_the_whole_plan(config, monkeypatch):
    """The model can only summarize the instructions that it is sent."""
    sent = []

    def fake_create(self, **kwargs):
        sent.append(kwargs["messages"][-1]["content"])
        return SimpleNamespace(
            choices=[SimpleNamespace(
                finish_reason="stop", message=SimpleNamespace(content=SUMMARY),
            )],
            usage={},
        )

    monkeypatch.setattr(Completions, "create", fake_create)
    extract_analysis_spec(config, LONG_PLAN, {"n_files": 0, "files": []})
    assert len(sent) == 1
    # Compare True or False, so that a failure does not print the whole plan.
    whole_plan_was_sent = LONG_PLAN in sent[0]
    assert whole_plan_was_sent


def test_runs_go_ahead_without_a_summary_if_the_plan_is_too_long(
    config, tmp_path, monkeypatch,
):
    """No summary is better than a summary of part of the plan.

    A service refuses a request that is too long for its model.  The agent must then
    get no summary, and it must still get the whole plan.
    """
    def refuse(self, **kwargs):
        raise ValueError("The request is longer than this model can read.")

    monkeypatch.setattr(Completions, "create", refuse)
    monkeypatch.setattr("reanalysis_tool.orchestrator._extract_text", lambda path: LONG_PLAN)
    plan_dir = tmp_path / "project" / "input" / "analysis_plan"
    (plan_dir / "plan.pdf").write_bytes(b"")
    workspace = tmp_path / "run_0001"
    summaries = []

    def agent(run_dir, summary):
        summaries.append(summary)
        return {"validation_status": "accepted"}

    run_with_agents(config, [workspace], ["any"], agent)
    assert summaries == [None]
    assert not (workspace / "work" / "analysis_spec.json").exists()
    agent_has_whole_plan = (workspace / "plan_text.md").read_text() == LONG_PLAN
    assert agent_has_whole_plan


def test_agents_are_told_to_read_every_line(tmp_path):
    """OpenCode shows an agent about 50,000 characters of a file at a time.

    The pre-analysis plan for the Benin study has 103,445 characters.  An agent that
    reads such a file once sees only the first part, so the prompt must tell it to
    continue to the end.
    """
    prompt = " ".join(_build_run_prompt(tmp_path, has_spec=False).split())
    assert "Read it ONCE" not in prompt
    assert "until you reach the end" in prompt
    for text in (prompt, TASK_INSTRUCTIONS):
        assert "Read every line of the plan carefully" in text
