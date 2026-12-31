"""Made-up replies and a stand-in model service for the tests about hypotheses.

Several test files use these: some about the replies that the tool accepts,
and some about what the tool tells the model.  Nothing here uses the network.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from click.testing import CliRunner
from openai.resources.chat.completions import Completions

from reanalysis_tool.cli import main
from reanalysis_tool.config import load_config
from reanalysis_tool.orchestrator import run_with_agents
from reanalysis_tool.spec_generator import extract_analysis_spec

DATA = "m1,m3,treat\n1,2,0\n0,1,1\n"

# The model writes this where the plan does not give an item.
NOT_STATED = "not stated"
# The tool writes this where the model left an item blank or out.
NOT_REPORTED = "not reported"

# The items that the tool keeps about the test of each hypothesis.  Each is text.
ITEMS = (
    "hypothesis_tested",
    "test_statistic",
    # What the statistic is compared with.  It stands between the statistic and
    # the p-value, as it does in a test, and it is not the way of getting the p-value.
    "reference_distribution",
    "p_value_method",
    "sidedness",
    "significance_level",
    "multiple_testing_adjustment",
    "confidence_interval",
    "role",
)
EVERY_PART = {"label", "statement", "outcomes", *ITEMS}

VOTED = {"outcome_column": "m1", "treatment_column": "treat", "model_family": "OLS"}

# The plan says everything about this hypothesis.  In each made-up hypothesis the
# reference distribution differs from the way of getting the p-value, so a tool
# that copies one into the other, or swaps the two, saves something else.
H1 = {
    "label": "H1",
    "statement": "Good news about the incumbent raises the share who vote for the incumbent.",
    "outcomes": ["vote for the incumbent (M1)"],
    "hypothesis_tested": "The average treatment effect of good news on M1 is zero.",
    "test_statistic": "t-statistic of the difference in means, with HC2 standard errors",
    "reference_distribution": "randomization distribution from 2000 permuted assignments",
    "p_value_method": "share of the permuted assignments with a statistic at least as large",
    "sidedness": "one-sided, in the direction of a positive effect",
    "significance_level": "0.05",
    "multiple_testing_adjustment": "Benjamini-Hochberg across H1 to H4",
    "confidence_interval": "estimate plus or minus 1.96 standard errors",
    "role": "confirmatory",
}
# The plan states this hypothesis, gives it no label, and says nothing of its test.
H2 = {
    "label": "",
    "statement": "Bad news about the incumbent lowers turnout.",
    "outcomes": ["turnout (M3)", "intention to vote in the next election"],
    **dict.fromkeys(ITEMS, NOT_STATED),
}
# A sharp hypothesis about effects other than zero, tested with a rank statistic,
# and inverted to make a confidence set.  The outcome is an index, so an effect
# of 0.05 is possible for every voter.  The tests are one-sided, as they must be
# to speak of the largest effects.  The entry has no label, and its statement is
# long.  The words "none" and "5 percent" are the plan's own.
H3 = {
    "label": "",
    "statement": (
        "Among voters who expected worse of the incumbent than the information "
        "showed, the information raises the evaluation of the incumbent, and it "
        "does so most for the few voters who respond most strongly, so that the "
        "effect is concentrated in the upper tail of the distribution of the "
        "outcome and is small or absent for most voters in the study."
    ),
    "outcomes": ["standardized index of evaluations of the incumbent"],
    "hypothesis_tested": (
        "Constant additive effect: y_i(1) = y_i(0) + tau for every voter i, "
        "for each tau from 0 to 1 in steps of 0.05."
    ),
    "test_statistic": "Stephenson rank statistic with s = 6",
    "reference_distribution": "exact permutation distribution within blocks",
    "p_value_method": "proportion of the assignments with a statistic at least as large",
    "sidedness": "one-sided, against effects larger than tau",
    "significance_level": "5 percent",
    "multiple_testing_adjustment": "none",
    "confidence_interval": (
        "Invert the test: the one-sided 95 percent confidence set holds every tau not rejected."
    ),
    "role": "secondary",
}
NO_COLUMN_FOR_EQ13 = {
    "analysis": "H10: effect of the information on the answer to question Eq13",
    "reason": "No column of the data holds the answers to Eq13.",
}
H10 = {
    "label": "H10",
    "statement": "The information changes the answer to question Eq13.",
    "outcomes": ["answer to question Eq13"],
    "hypothesis_tested": "No difference in means between the two groups.",
    "test_statistic": "two-sample t-statistic",
    "reference_distribution": "t distribution with n - 2 degrees of freedom",
    "p_value_method": NOT_STATED,
    "sidedness": "two-sided",
    "significance_level": "0.05",
    "multiple_testing_adjustment": NOT_STATED,
    "confidence_interval": NOT_STATED,
    "role": "exploratory",
}


def new_project(tmp_path: Path, monkeypatch) -> Path:
    """A new project with one data file and a made-up key."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "made-up-key")
    folder = tmp_path / "project"
    outcome = CliRunner().invoke(main, ["init", "--path", str(folder)])
    assert outcome.exit_code == 0, outcome.output
    (folder / "input" / "raw_data" / "data.csv").write_text(DATA)
    return folder


def stand_in_model_service(monkeypatch) -> SimpleNamespace:
    """Stand in for the model service.

    `reply` is the summary that the made-up model returns, as a Python dict.
    `requests` keeps what the tool sent each time.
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


def reply_with(hypotheses, estimands=(VOTED,), left_out=()) -> dict:
    """A made-up reply of the model."""
    return {
        "primary_outcome": "m1" if estimands else "",
        "estimands": list(estimands),
        "analyses_left_out": list(left_out),
        "hypotheses": hypotheses,
    }


# A summary of one data file with one column, as `compact_schema_summary` makes it.
SCHEMA = {
    "n_files": 1,
    "files": [{
        "filename": "data.csv", "format": "csv", "total_rows": 2, "rows_used": 2,
        "columns": [{
            "name": "m1", "dtype": "int64", "missing_pct": 0.0, "nunique_sample": 2,
            "nunique_file": 2, "missing_rows_file": 0, "sample_values": [1, 0],
        }],
    }],
}


def user_message_for(project: Path, model_service, plan: str, description: str) -> str:
    """The user message that the tool builds from a plan and a text about the data.

    The made-up project of `new_project` has an empty plan and no file that
    describes the data.  A test that needs a plan or such a text calls the
    function that builds the request, as the tool does, and reads what was sent.
    """
    model_service.reply = reply_with([H1])
    extract_analysis_spec(
        load_config(project / "config.yaml"), plan, SCHEMA, data_description=description,
    )
    (user,) = [m["content"] for m in model_service.requests[-1]["messages"] if m["role"] == "user"]
    return user
