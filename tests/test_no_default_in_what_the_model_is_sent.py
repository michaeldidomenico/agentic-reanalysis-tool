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

import approved_rules
import pytest
from hypotheses_support import (
    H1,
    NOT_STATED,
    new_project,
    reply_with,
    stand_in_model_service,
    start_one_run,
)

# Rules 3 and 4 as Jake Bowers read and rewrote them, without their numbers.
RULE_3 = approved_rules.RULE_3.removeprefix("3. ")
RULE_4 = approved_rules.RULE_4.removeprefix("4. ")
# Rule 3 now says that an estimator need not be a regression model, and gives one
# example of a calculation.  The example tells the model what kind of thing
# belongs in the field.  It does not tell the model what to write for a silent
# plan, so it is not a default.  It may stand in these two sentences and nowhere
# else in rule 3.
EXAMPLE_IN_RULE_3 = (
    "For example, a difference of means, used to estimate the average treatment effect, "
    'is a simple calculation that belongs in the "model_family" field.'
)
# Rule 5 says when to fill the field "cluster_variable".  It asks for a column
# of the data, and only if the plan speaks of clusters.  It names no kind of
# standard error to write in "vcov_type", and for a plan that says nothing of
# clusters the next sentence asks for null.
CLUSTER_COLUMN_IN_RULE_5 = (
    'In "cluster_variable" write the column that records the cluster of each unit, if the plan '
    "says that the units were assigned in clusters or that the standard errors are clustered."
)
# Rule 7 names the column that records clusters as a column that a design may
# require.  That is a fact about the data, not a kind of standard error.
CLUSTERS_IN_RULE_7 = (
    "So is the column that records the cluster of each unit in a cluster-randomized design."
)
# Rule 9 lists a difference in means among its examples of a test statistic.
STATISTICS_IN_RULE_9 = (
    "Some examples are a difference in means, a t-statistic, an M-statistic with a Huber "
    "score function, a Wilcoxon rank sum statistic, and a Stephenson rank statistic."
)
KINDS = ["nonrobust", "HC0", "HC1", "HC2", "HC3", "cluster"]
# Names by which a text could hand the model an estimator or a kind.  They are
# compared as whole words, without regard to capital letters, so that the "ols"
# in "controls" does not count.
A_METHOD = re.compile(
    r"\b(?:ols|logit|logistic|probit|hc[0-3]|hac|nonrobust|cluster|clustered"
    r"|differences? (?:of|in) means)\b",
    re.IGNORECASE,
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


def test_rule_3_asks_for_not_stated_and_names_an_estimator_only_as_an_example(request_sent):
    """The one estimator that rule 3 names stands in its example and nowhere else.

    The sentence that says what to write for a silent plan must still name no
    estimator.  A rule that said "if the plan states none, use a difference of
    means" would hold the same words and would be a default again.
    """
    rule_3 = rule(request_sent, 3)
    assert '"model_family"' in rule_3
    assert rule_3.count(EXAMPLE_IN_RULE_3) == 1
    assert A_METHOD.findall(EXAMPLE_IN_RULE_3) == ["difference of means"]
    rest_of_rule_3 = rule_3.replace(EXAMPLE_IN_RULE_3, "")
    assert f'"{NOT_STATED}"' in rest_of_rule_3
    assert A_METHOD.findall(rest_of_rule_3) == []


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
    Four other sentences may name a method, and each is given above with the
    reason: the example of a calculation in rule 3, the column of the clusters
    in rule 5, the clusters of a design in rule 7, and the examples of a test
    statistic in rule 9.  None of them says
    what to write for a silent plan.  Each is taken out once, whole, so that
    the same words in any other sentence are still found.  Everything else that
    is sent is searched here: both messages, and the form with its
    descriptions.  (H1, whose test statistic uses HC2 standard errors, is in
    the made-up reply and not in the request.)
    """
    messages = " ".join(" ".join(m["content"].split()) for m in request_sent["messages"])
    rule_4 = rule(request_sent, 4)
    rest = messages
    for allowed in (
        rule_4, EXAMPLE_IN_RULE_3, CLUSTER_COLUMN_IN_RULE_5, CLUSTERS_IN_RULE_7,
        STATISTICS_IN_RULE_9,
    ):
        assert rest.count(allowed) == 1, allowed
        rest = rest.replace(allowed, "")
    rest += json.dumps(request_sent["response_format"])
    assert A_METHOD.findall(rest) == []
