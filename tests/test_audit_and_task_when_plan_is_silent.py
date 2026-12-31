"""A plan that makes no commitment cannot be contradicted, and the agent is told so.

Jake Bowers asked for this.  Where the plan summary says "not stated" for the
standard errors, the plan made no commitment, so no choice of an analyst agent
can contradict it.  A warning there would mark an agent's own choice as a
departure from the plan, and the choices of the agents are what we want to
study.  Where the summary says "robust", the plan asked for robust standard
errors of no named kind, so any robust kind satisfies it and classical
standard errors do not.

`audit_spec_vs_code` looks for words in the text of the agent's code.  So the
code below is small and holds no word about standard errors beyond the one
that each test is about.  The names of the columns stand in a list of their
own, because the audit looks for each name as a whole string.
"""
from __future__ import annotations

import pytest
from hypotheses_support import (
    H1,
    NOT_STATED,
    new_project,
    reply_with,
    stand_in_model_service,
    start_one_run,
)

from reanalysis_tool.result_validator import audit_spec_vs_code

CLASSICAL = ".fit()"
# statsmodels gives classical standard errors under this name, and the name
# holds the letters of "robust".
CLASSICAL_BY_NAME = '.fit(cov_type="nonrobust")'
CLUSTERED = '.fit(cov_type="cluster", cov_kwds={"groups": df["m3"]})'


def summary_with(vcov_type: str) -> dict:
    """A plan summary with one estimand, as the audit receives it."""
    return {
        "primary_outcome": "m1",
        "estimands": [{
            "outcome_column": "m1",
            "treatment_column": "treat",
            "model_family": "OLS",
            "covariates": [],
            "fixed_effects": [],
            "vcov_type": vcov_type,
        }],
    }


def code_ending(fit: str) -> str:
    """An agent's analysis that names both columns and ends with `fit`."""
    return (
        "import statsmodels.formula.api as smf\n"
        'df = df.dropna(subset=["m1", "treat"])\n'
        f'res = smf.ols("m1 ~ treat", data=df){fit}\n'
    )


def hc(kind: int) -> str:
    return f'.fit(cov_type="HC{kind}")'


def about_standard_errors(findings) -> list:
    return [f for f in findings if "vcov_type" in (f.spec_item or "") or "vcov" in f.message]


@pytest.mark.parametrize("fit", [CLASSICAL, CLASSICAL_BY_NAME, hc(0), hc(2), hc(3), CLUSTERED])
def test_no_choice_of_standard_errors_contradicts_a_plan_that_states_none(fit):
    """The plan is silent, so the audit finds nothing, whatever the agent chose."""
    assert audit_spec_vs_code(summary_with(NOT_STATED), code_ending(fit)) == []


@pytest.mark.parametrize("fit", [hc(0), hc(1), hc(2), hc(3), CLUSTERED])
def test_any_robust_kind_satisfies_a_plan_that_asks_for_robust_of_no_kind(fit):
    """The plan named no kind, so the audit may not prefer one kind to another."""
    assert audit_spec_vs_code(summary_with("robust"), code_ending(fit)) == []


def test_classical_standard_errors_contradict_a_plan_that_asks_for_robust():
    (finding,) = audit_spec_vs_code(summary_with("robust"), code_ending(CLASSICAL))
    assert finding.severity == "warning"
    assert finding.spec_item == "vcov_type=robust"


def test_classical_standard_errors_asked_for_by_name_also_contradict_robust():
    """ "nonrobust" holds the letters of "robust" and is its opposite.

    An audit that looked for the plan's word anywhere in the code would take
    this request for classical standard errors as a robust one.
    """
    (finding,) = audit_spec_vs_code(summary_with("robust"), code_ending(CLASSICAL_BY_NAME))
    assert finding.severity == "warning"
    assert finding.spec_item == "vcov_type=robust"


# --- Behaviour that the change must leave alone ----------------------------


def test_a_plan_that_asks_for_hc2_is_still_checked_against_the_code():
    """A stated kind is a commitment of the plan, and the audit still holds agents to it."""
    assert audit_spec_vs_code(summary_with("HC2"), code_ending(hc(2))) == []
    (finding,) = audit_spec_vs_code(summary_with("HC2"), code_ending(CLASSICAL))
    assert finding.severity == "warning"
    assert finding.spec_item == "vcov_type=HC2"


def test_a_plan_that_asks_for_classical_standard_errors_still_gets_no_finding():
    """The audit never warned about "nonrobust", and old summary files hold that value."""
    for fit in (CLASSICAL, hc(2)):
        assert about_standard_errors(
            audit_spec_vs_code(summary_with("nonrobust"), code_ending(fit))
        ) == []


# --- What each analyst agent is told ---------------------------------------


def test_the_task_tells_the_agent_what_not_stated_means_in_the_summary(tmp_path, monkeypatch):
    """An agent that meets "not stated" must know that the choice is its own.

    Without a sentence about it, an agent could take "not stated" for the name
    of an estimator, or could stop.  The task is read from the file that the
    tool really writes in the folder of the run.  A person has to read the
    sentence itself: that the plan did not say, that the agent chooses, and
    that the agent records its choice and its reason in its output.
    """
    project = new_project(tmp_path, monkeypatch)
    stand_in_model_service(monkeypatch).reply = reply_with([H1])
    _, workspace = start_one_run(project)
    task = (workspace / "TASK.md").read_text()
    assert f'"{NOT_STATED}"' in task
    assert "work/analysis_spec.json" in task
