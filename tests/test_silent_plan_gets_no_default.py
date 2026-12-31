"""Where the plan is silent, the plan summary says "not stated" and nothing else.

Jake Bowers asked for this.  The summary of a pre-analysis plan records only
what the plan commits to.  Where the plan names no estimator, or says nothing
about standard errors, the tool supplies nothing.  Each analyst agent then
chooses for itself, and the variation among those choices is something we want
to study.  A value written by the tool ("OLS", "HC2", "nonrobust") would be read
downstream as the plan's commitment, and every agent would follow it.

The tests come in the order of what a fault would cost: first what is saved in
the summary file, then the form that a model service may enforce, then the
words of the instructions.  A unit test cannot show what a language model does
with rules 3 and 4, and their final wording needs a person's reading.  The tests
of the rules check only the names of the two fields, the two values that the
model is to write, and that the old defaults are gone.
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

EIGHT_VALUES = {"nonrobust", "HC0", "HC1", "HC2", "HC3", "cluster", "robust", NOT_STATED}


@pytest.fixture
def project(tmp_path, monkeypatch):
    return new_project(tmp_path, monkeypatch)


@pytest.fixture
def model_service(monkeypatch):
    return stand_in_model_service(monkeypatch)


def saved_estimand(project, model_service, estimand) -> dict:
    """The one estimand in the summary file, after the model replied with `estimand`.

    The tool hands the agents no summary at all when it cannot read a reply.
    The first assertion keeps such a failure apart from a wrong value.
    """
    model_service.reply = reply_with([H1], estimands=[estimand])
    handed, workspace = start_one_run(project)
    assert handed is not None, "the tool refused the reply, so no summary was saved"
    (saved,) = summary_file(workspace)["estimands"]
    return saved


# --- What is saved ---------------------------------------------------------


def test_a_reply_that_omits_the_standard_errors_is_saved_as_not_stated(project, model_service):
    """A missing value must never become "nonrobust".

    A model service that does not enforce the form may return an estimand with
    no "vcov_type".  "nonrobust" in its place would tell every agent that the
    plan asks for classical standard errors, which the plan never said.
    `VOTED` is such an estimand: it has no "vcov_type".
    """
    assert "vcov_type" not in VOTED
    saved = saved_estimand(project, model_service, VOTED)
    assert saved["vcov_type"] == NOT_STATED


def test_a_reply_of_not_stated_is_saved_in_those_words(project, model_service):
    """The model's "not stated" reaches the agents unchanged, for both fields.

    This passes before the change, because both fields accept any text.  It
    stays as a guard: a later check of allowed values must not refuse or
    rewrite the label.
    """
    silent = {**VOTED, "model_family": NOT_STATED, "vcov_type": NOT_STATED}
    saved = saved_estimand(project, model_service, silent)
    assert saved["model_family"] == NOT_STATED
    assert saved["vcov_type"] == NOT_STATED


@pytest.mark.parametrize("stated", ["HC2", "cluster", "nonrobust", "robust"])
def test_what_the_plan_states_about_standard_errors_is_saved_unchanged(
    project, model_service, stated
):
    """The change removes the tool's defaults, not the plan's choices.

    A plan may ask for HC2, for clustered or for classical standard errors, or
    for robust ones without naming the kind.  Each is a commitment of the plan
    and is saved as the model gave it.
    """
    saved = saved_estimand(project, model_service, {**VOTED, "vcov_type": stated})
    assert saved["vcov_type"] == stated
    assert saved["model_family"] == "OLS"


@pytest.mark.parametrize("old_value", ["nonrobust", "HC2"])
def test_a_summary_file_of_an_older_version_loads_with_its_value(tmp_path, old_value):
    """Old runs are data.  Reading one must not rewrite what was saved in it.

    The older version wrote every key of an estimand, so the file here has
    them all.
    """
    old_estimand = {
        "outcome_column": "m1",
        "treatment_column": "treat",
        "model_family": "OLS",
        "covariates": [],
        "fixed_effects": [],
        "vcov_type": old_value,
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
    assert loaded.vcov_type == old_value
    assert loaded.model_family == "OLS"


# --- What the tool sends: the form and the instructions --------------------


@pytest.fixture
def request_sent(project, model_service) -> dict:
    """What the tool really sent to the model service for one run.

    Reading the constants in `spec_generator` would not do: the tool could hold
    the right text there and still send the model something else.
    """
    model_service.reply = reply_with([H1])
    start_one_run(project)
    return model_service.requests[0]


def rule(request_sent, number: int) -> str:
    """The text of one numbered rule of the instructions, on one line."""
    (system,) = [m for m in request_sent["messages"] if m["role"] == "system"]
    sent = " ".join(system["content"].split())
    start, end = f" {number}. ", f" {number + 1}. "
    assert sent.count(start) == 1, f"cannot find where rule {number} starts"
    assert sent.count(end) == 1, f"cannot find where rule {number} ends"
    return sent.split(start)[1].split(end)[0]


def test_the_form_lets_the_model_say_not_stated_or_robust(request_sent):
    """A service that enforces the form must not force the model to pick a kind.

    With only the six kinds in the form, a model that reads a silent plan has
    to choose one of them, and its choice is saved as the plan's.
    """
    estimand = request_sent["response_format"]["json_schema"]["schema"]["properties"][
        "estimands"
    ]["items"]
    assert set(estimand["properties"]["vcov_type"]["enum"]) == EIGHT_VALUES


def test_the_form_requires_the_standard_errors_of_every_estimand(request_sent):
    """A model that may leave the field out never has to say that the plan is silent."""
    estimand = request_sent["response_format"]["json_schema"]["schema"]["properties"][
        "estimands"
    ]["items"]
    assert {"outcome_column", "model_family", "vcov_type"} <= set(estimand["required"])


def test_rule_3_asks_for_not_stated_where_the_plan_names_no_estimator(request_sent):
    rule_3 = rule(request_sent, 3)
    assert '"model_family"' in rule_3
    assert f'"{NOT_STATED}"' in rule_3


def test_rule_4_asks_for_not_stated_or_robust_and_names_no_kind(request_sent):
    """ "robust" is for a plan that asks for robust standard errors of no named kind.

    The quotation marks matter: rule 4 used the word robust before the change,
    in "robust standard errors", so the bare word would prove nothing.
    """
    rule_4 = rule(request_sent, 4)
    assert '"vcov_type"' in rule_4
    assert f'"{NOT_STATED}"' in rule_4
    assert '"robust"' in rule_4


@pytest.mark.parametrize("number", [3, 4])
@pytest.mark.parametrize("old_default", ["default", "OLS", "logistic", "HC2"])
def test_rules_3_and_4_offer_no_default(request_sent, number, old_default):
    """The words by which the two rules once supplied a value are gone from them."""
    assert old_default.lower() not in rule(request_sent, number).lower()


def test_rule_9_no_longer_sets_itself_apart_from_rules_3_and_4(request_sent):
    """Rule 9 said that rules 3 and 4 had a fallback value and it had none.

    Once no rule has one, the sentence would tell the model that rules 3 and 4
    still do.
    """
    (system,) = [m for m in request_sent["messages"] if m["role"] == "system"]
    assert "Rules 3 and 4 do not apply here" not in " ".join(system["content"].split())
