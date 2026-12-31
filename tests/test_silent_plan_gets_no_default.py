"""Where the plan is silent, the plan summary says "not stated" and nothing else.

Jake Bowers asked for this.  The summary of a pre-analysis plan records only
what the plan commits to.  Where the plan names no estimator, or says nothing
about standard errors, the tool supplies nothing.  Each analyst agent then
chooses for itself, and the variation among those choices is something we want
to study.  A value written by the tool ("OLS", "HC2", "nonrobust") would be read
downstream as the plan's commitment, and every agent would follow it.

This file is about what the tool saves in the summary file after the model
replied, and about what it reads back from a file saved earlier.  What the tool
sends to the model is tested in `test_no_default_in_what_the_model_is_sent.py`.
"""
from __future__ import annotations

import json

import pytest
from hypotheses_support import (
    H1,
    NOT_STATED,
    VOTED,
    new_project,
    reply_with,
    stand_in_model_service,
    start_one_run,
    summary_file,
)

from reanalysis_tool.spec_generator import load_spec

# A second estimand of the same made-up data, with nothing about its methods.
TURNOUT = {"outcome_column": "m3", "treatment_column": "treat"}


@pytest.fixture
def project(tmp_path, monkeypatch):
    return new_project(tmp_path, monkeypatch)


@pytest.fixture
def model_service(monkeypatch):
    return stand_in_model_service(monkeypatch)


def saved_estimands(project, model_service, estimands) -> list:
    """The estimands in the summary file, after the model replied with `estimands`.

    The tool hands the agents no summary at all when it cannot read a reply.
    The first assertion keeps such a failure apart from a wrong value.
    """
    model_service.reply = reply_with([H1], estimands=estimands)
    handed, workspace = start_one_run(project)
    assert handed is not None, "the tool refused the reply, so no summary was saved"
    return summary_file(workspace)["estimands"]


# --- A reply that gives nothing --------------------------------------------


def test_a_reply_that_omits_the_standard_errors_is_saved_as_not_stated(project, model_service):
    """A missing value must never become "nonrobust".

    A model service that does not enforce the form may return an estimand with
    no "vcov_type".  "nonrobust" in its place would tell every agent that the
    plan asks for classical standard errors, which the plan never said.
    `VOTED` is such an estimand: it has no "vcov_type".
    """
    assert "vcov_type" not in VOTED
    (saved,) = saved_estimands(project, model_service, [VOTED])
    assert saved["vcov_type"] == NOT_STATED


def test_a_reply_that_omits_the_estimator_is_saved_as_not_stated(project, model_service):
    """Before the change the tool refused such a reply, and the agents got no summary.

    A plan that names no estimator is no reason to lose the outcomes, the
    covariates and the hypotheses that the model did find in it.
    """
    assert "model_family" not in TURNOUT
    (saved,) = saved_estimands(project, model_service, [TURNOUT])
    assert saved["model_family"] == NOT_STATED


@pytest.mark.parametrize("nothing", [None, "", "  "])
@pytest.mark.parametrize("field", ["model_family", "vcov_type"])
def test_null_or_blank_is_saved_as_not_stated(project, model_service, field, nothing):
    """Null and blank text say as little about the plan as a missing field does.

    Before the change a null cost the agents the whole summary, and blank text
    was saved as it came, a value that is neither a method nor the label.
    """
    (saved,) = saved_estimands(project, model_service, [{**VOTED, field: nothing}])
    assert saved[field] == NOT_STATED


def test_each_estimand_is_repaired_on_its_own(project, model_service):
    """Only the estimand that gives nothing gets the label.

    The first estimand states both methods and keeps them.  The second gives
    null for both.  A repair of the first estimand only, or one that wrote the
    label into every estimand, would fail here.
    """
    stated = {**VOTED, "vcov_type": "HC2"}
    silent = {**TURNOUT, "model_family": None, "vcov_type": None}
    first, second = saved_estimands(project, model_service, [stated, silent])
    assert (first["model_family"], first["vcov_type"]) == ("OLS", "HC2")
    assert (second["model_family"], second["vcov_type"]) == (NOT_STATED, NOT_STATED)


# --- A reply that gives something ------------------------------------------


def test_a_reply_of_not_stated_is_saved_in_those_words(project, model_service):
    """The model's "not stated" reaches the agents unchanged, for both fields.

    This passed before the change too, because both fields accept any text.  It
    stays as a guard: a later check of allowed values must not refuse or
    rewrite the label.
    """
    silent = {**VOTED, "model_family": NOT_STATED, "vcov_type": NOT_STATED}
    (saved,) = saved_estimands(project, model_service, [silent])
    assert saved["model_family"] == NOT_STATED
    assert saved["vcov_type"] == NOT_STATED


@pytest.mark.parametrize("stated", [
    "HC2", "cluster", "nonrobust", "robust",
    # Kinds that the tool does not know.  A plan may name any of them.
    "N/A", "wild bootstrap", "Newey-West", "CR2",
])
def test_what_the_model_states_about_standard_errors_is_saved_as_sent(
    project, model_service, stated
):
    """The change removes the tool's defaults, not the plan's choices.

    A plan may ask for HC2, for clustered or classical standard errors, for
    robust ones without naming the kind, or for a kind that the tool has never
    heard of.  Each is saved as the model gave it.  A tool that wrote "not
    stated" over text that it does not know would erase a commitment of the plan.
    """
    (saved,) = saved_estimands(project, model_service, [{**VOTED, "vcov_type": stated}])
    assert saved["vcov_type"] == stated
    assert saved["model_family"] == "OLS"


@pytest.mark.parametrize("field, given, saved_as", [
    ("vcov_type", "hc2", "HC2"),
    ("vcov_type", " HC3 ", "HC3"),
    ("vcov_type", " Cluster ", "cluster"),
    ("vcov_type", "NonRobust", "nonrobust"),
    ("vcov_type", "ROBUST", "robust"),
    ("vcov_type", "Not Stated", NOT_STATED),
    ("model_family", " Not stated", NOT_STATED),
])
def test_a_known_value_in_another_spelling_is_saved_in_the_known_spelling(
    project, model_service, field, given, saved_as
):
    """Capital letters and spaces around a known value are the model's, not the plan's.

    The audit and the agents compare these values as text, so "hc2" and "HC2"
    must not look like two commitments, and "Not Stated" must not look like the
    name of a method.  The repair goes to the known spelling and never to "not
    stated": "hc2" is a stated kind.
    """
    (saved,) = saved_estimands(project, model_service, [{**VOTED, field: given}])
    assert saved[field] == saved_as


def test_an_estimator_in_the_plan_s_words_is_saved_exactly_as_sent(project, model_service):
    """Rule 3 asks for the plan's words, and the tool knows no spelling of an estimator.

    So the tool changes nothing in them, not a capital letter and not a space.
    """
    plans_words = " Logistic regression with block fixed effects "
    (saved,) = saved_estimands(project, model_service, [{**VOTED, "model_family": plans_words}])
    assert saved["model_family"] == plans_words


# --- A file saved earlier --------------------------------------------------


@pytest.mark.parametrize("old_family, old_vcov", [
    ("OLS", "nonrobust"),
    ("OLS", "HC2"),
    # The repairs above are for a reply of the model.  None of them may run here.
    ("ols", "hc2"),
    (" Logit ", " Cluster "),
    ("OLS", "Newey-West"),
    ("OLS", "N/A"),
    ("OLS", ""),
])
def test_a_summary_file_of_an_older_version_loads_with_its_values(
    tmp_path, old_family, old_vcov
):
    """Old runs are data.  Reading one must not rewrite what was saved in it.

    The older version wrote "nonrobust" where the model gave nothing, so that
    value in an old file does not show what the plan said.  Rewriting it would
    not recover what the plan said either, and the agents of that run did read
    "nonrobust".  The older version wrote every key of an estimand, so the file
    here has them all.
    """
    old_estimand = {
        "outcome_column": "m1",
        "treatment_column": "treat",
        "model_family": old_family,
        "covariates": [],
        "fixed_effects": [],
        "vcov_type": old_vcov,
        "cluster_variable": None,
        "exclusion_rules": [],
        "transformations": [],
        "notes": "",
    }
    old_file = {
        "schema_version": "1.0",
        "spec_id": "shared",
        "plan_id": "plan",
        "estimands": [old_estimand],
        "primary_outcome": "m1",
        "analyses_left_out": [],
        "hypotheses": [],
        "hypotheses_note": "",
    }
    (tmp_path / "work").mkdir()
    (tmp_path / "work" / "analysis_spec.json").write_text(json.dumps(old_file))
    (loaded,) = load_spec(tmp_path).estimands
    assert (loaded.model_family, loaded.vcov_type) == (old_family, old_vcov)
