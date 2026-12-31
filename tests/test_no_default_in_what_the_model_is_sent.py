"""Nothing that the tool sends to the model supplies an estimator or a kind of standard error.

Jake Bowers asked for this.  Where a plan is silent the model is to write "not
stated", so that each analyst agent chooses for itself.  The instructions once
told the model to write "OLS", "logistic" or "HC2" in that case, and the form
let the model answer only with one of six kinds of standard error.

Every test reads the request that the tool really sends.  Reading the constants
in `spec_generator` would not do: the tool could hold the right text there and
still send the model something else.

A unit test cannot show what a language model does with rules 3 and 4.  Jake
Bowers decided their wording, and one test holds the two rules to it.  The
other tests say what that wording must keep if somebody changes it later.
"""
from __future__ import annotations

import json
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

RULE_3 = (
    'In the field named "model_family", write the estimator that the plan names for this '
    "estimand, in the plan's words. If the plan names none, write exactly \"not stated\"."
)
RULE_4 = (
    'In the field named "vcov_type", write the kind of standard error that the plan names: '
    '"nonrobust", "HC0", "HC1", "HC2", "HC3" or "cluster". If the plan names another kind, '
    "write the plan's words for it. If the plan asks for robust standard errors and does not "
    'say which kind, write "robust". If the plan says nothing about standard errors, write '
    'exactly "not stated".'
)
KINDS = ["nonrobust", "HC0", "HC1", "HC2", "HC3", "cluster"]
# Names by which a text could hand the model an estimator or a kind.  They are
# compared as whole words, without regard to capital letters, so that the "ols"
# in "controls" does not count.
A_METHOD = re.compile(
    r"\b(?:ols|logit|logistic|probit|hc[0-3]|hac|nonrobust|cluster|clustered)\b", re.IGNORECASE
)


@pytest.fixture
def request_sent(tmp_path, monkeypatch) -> dict:
    """What the tool sent to the model service for one run."""
    project = new_project(tmp_path, monkeypatch)
    model_service = stand_in_model_service(monkeypatch)
    model_service.reply = reply_with([H1])
    start_one_run(project)
    return model_service.requests[0]


def instructions(request_sent) -> str:
    """The system message, on one line."""
    (system,) = [m for m in request_sent["messages"] if m["role"] == "system"]
    return " ".join(system["content"].split())


def rule(request_sent, number: int) -> str:
    """The text of one numbered rule of the instructions, on one line."""
    sent = instructions(request_sent)
    start, end = f" {number}. ", f" {number + 1}. "
    assert sent.count(start) == 1, f"cannot find where rule {number} starts"
    assert sent.count(end) == 1, f"cannot find where rule {number} ends"
    return sent.split(start)[1].split(end)[0]


def form_of_an_estimand(request_sent) -> dict:
    return request_sent["response_format"]["json_schema"]["schema"]["properties"][
        "estimands"
    ]["items"]


# --- The form --------------------------------------------------------------


def test_the_form_takes_any_text_for_the_standard_errors(request_sent):
    """A service that enforces the form must not force the model to pick a kind.

    With a list of allowed kinds in the form, a model that reads a silent plan
    has to choose one of them, and its choice is saved as the plan's.  A model
    that reads a plan with Newey-West or CR2 standard errors, or a bootstrap,
    has to misreport it.
    """
    assert form_of_an_estimand(request_sent)["properties"]["vcov_type"] == {"type": "string"}


def test_the_form_requires_the_estimator_and_the_standard_errors(request_sent):
    """A model that may leave a field out never has to say that the plan is silent."""
    required = set(form_of_an_estimand(request_sent)["required"])
    assert {"outcome_column", "model_family", "vcov_type"} <= required


# --- Rules 3 and 4 ---------------------------------------------------------


def test_rules_3_and_4_are_sent_in_the_words_that_were_decided(request_sent):
    assert rule(request_sent, 3) == RULE_3
    assert rule(request_sent, 4) == RULE_4


def test_rule_3_asks_for_not_stated_and_names_no_estimator(request_sent):
    rule_3 = rule(request_sent, 3)
    assert '"model_family"' in rule_3
    assert f'"{NOT_STATED}"' in rule_3
    assert A_METHOD.findall(rule_3) == []


def test_rule_4_lists_each_kind_once(request_sent):
    """Rule 4 has to name the kinds, so that the model spells them as the audit does.

    A rule that also recommended one of them would name it a second time.
    """
    rule_4 = rule(request_sent, 4)
    assert '"vcov_type"' in rule_4
    for kind in KINDS:
        assert rule_4.count(f'"{kind}"') == 1, kind
        assert len(re.findall(rf"\b{kind}\b", rule_4, re.IGNORECASE)) == 1, kind


def test_the_sentences_of_rule_4_about_robust_and_not_stated_name_no_kind(request_sent):
    """ "robust" is for a plan that asks for robust standard errors of no named kind.

    The old rule 4 answered that case with "HC2".  The quotation marks matter:
    the old rule also used the word robust, in "robust standard errors", so the
    bare word would prove nothing.
    """
    sentences = rule(request_sent, 4).split(". ")
    for value in ("robust", NOT_STATED):
        (sentence,) = [s for s in sentences if f'"{value}"' in s]
        assert A_METHOD.findall(sentence) == [], sentence


def test_rule_9_no_longer_sets_itself_apart_from_rules_3_and_4(request_sent):
    """Rule 9 said that rules 3 and 4 had a fallback value and it had none.

    Once no rule has one, the sentence would tell the model that rules 3 and 4
    still do.
    """
    assert "Rules 3 and 4" not in instructions(request_sent)
    assert "fallback" not in instructions(request_sent)


# --- The whole request -----------------------------------------------------


def test_nothing_else_in_the_request_names_an_estimator_or_a_kind(request_sent):
    """The default must not move to another rule, to the other message, or to the form.

    Rule 4 lists the kinds, and the tests above say what it may do with them.
    Everything else that is sent is searched here: both messages, and the form
    with its descriptions.  (H1, whose test statistic uses HC2 standard errors,
    is in the made-up reply and not in the request.)
    """
    messages = " ".join(" ".join(m["content"].split()) for m in request_sent["messages"])
    rule_4 = rule(request_sent, 4)
    assert messages.count(rule_4) == 1
    rest = messages.replace(rule_4, "") + json.dumps(request_sent["response_format"])
    assert A_METHOD.findall(rest) == []
