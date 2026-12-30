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

# Longer than the plan for the Benin study of Metaketa I, which has 103,445
# characters.  The estimator is in the last sentence.
LONG_PLAN = "The study informs voters about their politicians.\n" * 2200 + ESTIMATOR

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

    This service refuses the whole plan and would accept a shorter request.  The
    tool must not shorten the plan to get a summary.  The agent must then get no
    summary, and it must still get the whole plan.
    """
    requests = []

    def refuse_the_whole_plan(self, **kwargs):
        content = kwargs["messages"][-1]["content"]
        requests.append(LONG_PLAN in content)
        if LONG_PLAN in content:
            raise ValueError("The request is longer than this model can read.")
        return SimpleNamespace(
            choices=[SimpleNamespace(
                finish_reason="stop", message=SimpleNamespace(content=SUMMARY),
            )],
            usage={},
        )

    monkeypatch.setattr(Completions, "create", refuse_the_whole_plan)
    monkeypatch.setattr("reanalysis_tool.orchestrator._extract_text", lambda path: LONG_PLAN)
    plan_dir = tmp_path / "project" / "input" / "analysis_plan"
    (plan_dir / "plan.pdf").write_bytes(b"")
    workspace = tmp_path / "run_0001"
    summaries = []

    def agent(run_dir, summary):
        summaries.append(summary)
        return {"validation_status": "accepted"}

    run_with_agents(config, [workspace], ["any"], agent)
    # Every request carried the whole plan, so the orchestrator did not cut it.
    assert requests and all(requests)
    assert summaries == [None]
    assert not (workspace / "work" / "analysis_spec.json").exists()
    agent_has_whole_plan = (workspace / "plan_text.md").read_text() == LONG_PLAN
    assert agent_has_whole_plan


@pytest.mark.parametrize("has_spec", [False, True])
def test_agents_are_told_to_read_every_line(tmp_path, has_spec):
    """An agent that reads a long plan once sees only its first part.

    In our trial runs, OpenCode's file reader returned the first 765 lines of an
    854-line plan and then printed "Output truncated. Continue reading with offset".
    The Benin plan has 1,658 lines.  So the prompt and TASK.md must both tell the
    agent to read to the end, whether or not it also has a summary.
    """
    prompt = " ".join(_build_run_prompt(tmp_path, has_spec=has_spec).split())
    task = " ".join(TASK_INSTRUCTIONS.split())
    assert "Read it ONCE" not in prompt
    for text in (prompt, task):
        assert "Read every line of the plan carefully" in text
        assert "until you reach the end" in text
