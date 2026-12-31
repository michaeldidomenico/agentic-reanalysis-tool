"""A plan that makes no commitment cannot be contradicted, and the agent is told so.

Jake Bowers asked for this.  Where the plan summary says "not stated" for the
standard errors, the plan made no commitment, so no choice of an analyst agent
can contradict it.  A warning there would mark an agent's own choice as a
departure from the plan, and the choices of the agents are what we want to
study.

Where the summary says "robust", or names one of the kinds HC0, HC1, HC2, HC3
or cluster, `audit_spec_vs_code` asks one thing of the agent's code: that it
asks for some robust kind of standard error.  It does not tell one robust kind
from another.  It finds the request among the quoted strings of the code, such
as the "HC2" in `cov_type="HC2"`, and it compares whole strings.  A comment, a
longer name such as "cluster_size", and the word "nonrobust" are no request.

The code below is small and holds no quoted string about standard errors beyond
the one that each test is about.
"""
from __future__ import annotations

import re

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
HAC = '.fit(cov_type="HAC", cov_kwds={"maxlags": 1})'
# Each of these holds the letters of a robust kind and asks for none.
NO_REQUEST = [
    ".fit()  # HC2 would be the robust kind",
    ".fit()\nfrom sklearn.cluster import KMeans",
    ".fit()\nhc3_note = 1",
    '.fit()\nsizes = df["cluster_size"]',
    CLASSICAL_BY_NAME,
]


def summary_with(*vcov_types) -> dict:
    """A plan summary as the audit receives it, with one estimand for each value given."""
    outcomes = ["m1", "m3"]
    return {
        "primary_outcome": "m1",
        "estimands": [
            {
                "outcome_column": outcomes[i],
                "treatment_column": "treat",
                "model_family": "OLS",
                "covariates": [],
                "fixed_effects": [],
                "vcov_type": vcov_type,
            }
            for i, vcov_type in enumerate(vcov_types)
        ],
    }


def code_ending(fit: str) -> str:
    """An agent's analysis that names the three columns and ends with `fit`."""
    return (
        "import statsmodels.formula.api as smf\n"
        'df = df.dropna(subset=["m1", "m3", "treat"])\n'
        f'res = smf.ols("m1 ~ treat", data=df){fit}\n'
    )


def hc(kind: int) -> str:
    return f'.fit(cov_type="HC{kind}")'


# --- A plan that is silent -------------------------------------------------


@pytest.mark.parametrize("fit", [CLASSICAL, CLASSICAL_BY_NAME, hc(0), hc(2), hc(3), CLUSTERED])
def test_no_choice_of_standard_errors_contradicts_a_plan_that_states_none(fit):
    """The plan is silent, so the audit finds nothing, whatever the agent chose."""
    assert audit_spec_vs_code(summary_with(NOT_STATED), code_ending(fit)) == []


def test_a_summary_with_no_word_about_standard_errors_gets_no_finding():
    """A summary that lacks the key says no more about the plan than "not stated" does."""
    summary = summary_with(NOT_STATED)
    del summary["estimands"][0]["vcov_type"]
    assert audit_spec_vs_code(summary, code_ending(CLASSICAL)) == []


def test_a_silent_estimand_does_not_end_the_audit_of_the_next_one():
    """The first estimand states nothing.  The second asks for HC2 and the code has none."""
    (finding,) = audit_spec_vs_code(summary_with(NOT_STATED, "HC2"), code_ending(CLASSICAL))
    assert finding.spec_item == "vcov_type=HC2"


def test_a_silent_estimand_still_has_its_outcome_checked():
    """Silence about standard errors is not silence about the outcome."""
    summary = summary_with(NOT_STATED)
    summary["estimands"][0]["outcome_column"] = "absent"
    (finding,) = audit_spec_vs_code(summary, code_ending(CLASSICAL))
    assert finding.severity == "critical"
    assert finding.spec_item == "outcome_column=absent"


# --- A plan that asks for robust standard errors ---------------------------


@pytest.mark.parametrize("asked", ["robust", "HC2", "cluster"])
@pytest.mark.parametrize("fit", [hc(0), hc(1), hc(2), hc(3), CLUSTERED, HAC])
def test_a_request_for_any_robust_kind_satisfies_the_audit(asked, fit):
    """The audit does not tell one robust kind from another.

    For "robust" that is what the plan asks: it named no kind, so the audit may
    not prefer one.  For a named kind it is a limit of the audit: code with HC3
    passes under a plan that asks for HC2.  The test states the limit so that
    nobody reads the audit as a check of the exact kind.
    """
    assert audit_spec_vs_code(summary_with(asked), code_ending(fit)) == []


@pytest.mark.parametrize("asked", ["robust", "HC2", "cluster"])
@pytest.mark.parametrize("fit", [CLASSICAL, *NO_REQUEST])
def test_code_that_asks_for_no_robust_kind_gets_a_warning(asked, fit):
    """Classical standard errors contradict a plan that asks for robust ones.

    An audit that looked for the letters anywhere in the code would take a
    comment, a column named "cluster_size", or "nonrobust", the request for
    classical standard errors, as a robust kind.
    """
    (finding,) = audit_spec_vs_code(summary_with(asked), code_ending(fit))
    assert finding.severity == "warning"
    assert finding.spec_item == f"vcov_type={asked}"


# --- Plans that the audit does not check -----------------------------------


@pytest.mark.parametrize("asked", ["nonrobust", "wild bootstrap", "Newey-West", "N/A"])
@pytest.mark.parametrize("fit", [CLASSICAL, hc(2)])
def test_classical_or_unknown_standard_errors_in_the_plan_get_no_finding(asked, fit):
    """The audit never warned about "nonrobust", and old summary files hold that value.

    Of a kind that the tool does not know, the audit cannot say which code
    would satisfy it, so it says nothing.
    """
    assert audit_spec_vs_code(summary_with(asked), code_ending(fit)) == []


# --- What each analyst agent is told ---------------------------------------


@pytest.fixture
def task(tmp_path, monkeypatch) -> str:
    """The task as the tool really writes it in the folder of a run, on one line."""
    project = new_project(tmp_path, monkeypatch)
    stand_in_model_service(monkeypatch).reply = reply_with([H1])
    _, workspace = start_one_run(project)
    return " ".join((workspace / "TASK.md").read_text().split())


def test_the_rule_about_fitting_says_what_not_stated_means_and_where_to_record(task):
    """An agent that meets "not stated" must know that the choice is its own.

    Without a sentence about it, an agent could take "not stated" for the name
    of an estimator, or could stop.  The test checks that Execution Rule 5, the
    rule about fitting the models, names the label, the two fields that may
    hold it, and `decision_notes`, the part of each result in
    `output/results.json` where agents already record their choices.  The whole
    task would not do: it names `decision_notes` in other places as well.  A
    person has to read the sentences themselves.
    """
    rules = task.split("## Execution Rules")[1]
    rule_5 = rules.split(" 5. ")[1].split(" 6. ")[0]
    for name in (f'"{NOT_STATED}"', "`model_family`", "`vcov_type`", "`decision_notes`",
                 "`output/results.json`"):
        assert name in rule_5, name


def test_the_task_names_no_estimator_and_no_kind_of_standard_error(task):
    """The default must not move from the model's instructions to the agents' task.

    The old task said "smf.ols or smf.logit".  Whole words are compared without
    regard to capital letters, so the "ols" of "smf.ols" counts and the "ols"
    of "controls" would not.
    """
    methods = r"\b(?:ols|logit|logistic|probit|hc[0-3]|hac|nonrobust|cluster|clustered)\b"
    assert re.findall(methods, task, re.IGNORECASE) == []


def test_the_task_no_longer_speaks_of_a_requested_or_a_default_value(task):
    """Both phrases told the agent that the summary always holds a method to use.

    The old rule 5 said to fit "with the requested variance estimator", with no
    word about a plan that requests none.  The old text about the summary
    called its values "a default or an inference", and the tool no longer
    writes a default.
    """
    assert "requested variance estimator" not in task
    assert "a default" not in task
