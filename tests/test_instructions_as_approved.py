"""The model is sent the instructions that Jake Bowers read and rewrote, and no others.

The tool asks a language model to summarize a pre-analysis plan.  What the
model writes depends on the instructions that it is sent: an opening paragraph,
a paragraph about the plan's own words, and rules 1 to 9.  Jake Bowers, a
statistician, read every sentence of them and rewrote many.  Among other
things he took out the words "the hypothesis that the test may reject", wrote
"null hypothesis" in their place, and said what a test statistic, a reference
distribution and a p-value each are.  `approved_rules.py` holds his text.

No test can show what a model does with a sentence.  These tests check that
the tool sends his sentences, all of them, in his order, with nothing between
or after them.  They read the request that the tool really sends: the tool
could hold the approved text in a constant and still send an older copy.

The line breaks of the instructions carry no meaning, so both texts are
compared after every run of spaces and line breaks is made one space.
"""
from __future__ import annotations

import json

import approved_rules
import pytest
from hypotheses_support import H1, new_project, reply_with, stand_in_model_service, start_one_run

# Wordings that Jake Bowers took out.  Most stood in the instructions that the
# tool sent before.  Two never reached the code: "seeks to reject" and "constant
# within a block" stood only in drafts that he read and turned down.  Each is
# given with the reason, because a later writer may want one of them back.
REMOVED = {
    "research methods compiler": "the opening now says what the model reads and records",
    "seeks to reject": "a test does not seek; the entry now says null hypothesis",
    "may reject": "the entry for hypothesis_tested now says null hypothesis",
    "The plan decides both": "a plan decides nothing; researchers do",
    "A directional statement": "the entry for sidedness now gives an example in its place",
    "Rules 3 and 4 do not apply here": "no rule has a fallback value any more",
    "the parts of the entry": "the rule now says field throughout, as rules 1 to 8 do",
    "constant within a block": "an example that was dropped",
    "The other numbers of a column": "rule 8 now names the three numbers",
    "Do not turn the statement into a hypothesis of no effect": "said once, in other words",
    "the plan names": "a plan states an estimator; it does not name one",
    "plan does not name": "the same",
    "that is, the reference distribution": (
        "the reference distribution has a field of its own and is not the p-value's method"
    ),
    "Every column you reference MUST appear": (
        "rule 1 now opens by saying what to write where a field asks for a column, and gives "
        "the one exception, an outcome that the researchers combine from several columns"
    ),
    "If no column fits, leave that analysis out, as rule 7 says": (
        "rule 1 now leaves an analysis out for the outcome, the treatment or a variable of the "
        "design, and keeps it when only a covariate has no column"
    ),
    'When "nunique_file" is 1 and "missing_rows_file" is above 0, the rows with no value may be '
    "the second value of the column, for example a treatment recorded as 1 or left blank.": (
        "an empty cell in a treatment column is usually a missing value, so rule 8 now says that "
        "the model does not know the value of such rows and that the column has one known value"
    ),
    'write "not stated" in "column"': (
        'rule 2 now has the model write "several columns" or "no column" for an exclusion that '
        'the plan states. "not stated" means only that the plan did not say, and an analyst '
        "agent that read it in a stated exclusion could treat the exclusion as optional"
    ),
}


@pytest.fixture
def request_sent(tmp_path, monkeypatch) -> dict:
    """What the tool sent to the model service for one run of a made-up project."""
    project = new_project(tmp_path, monkeypatch)
    model_service = stand_in_model_service(monkeypatch)
    model_service.reply = reply_with([H1])
    start_one_run(project)
    return model_service.requests[0]


@pytest.fixture
def instructions(request_sent) -> str:
    """The system message that was sent, with each run of spaces made one space."""
    (system,) = [m for m in request_sent["messages"] if m["role"] == "system"]
    return " ".join(system["content"].split())


def test_the_tests_copy_of_the_text_has_nine_numbered_rules_one_long_dash_and_no_old_wording():
    """A guard on `approved_rules.py`.  It passes before and after the implementation.

    It does not compare the copy with the file that Jake Bowers approved: that
    file is not in the repository.  It checks four things that a damaged copy
    would lack, because every test below compares with the copy.  Each rule
    begins with its number.  Each constant is one line with single spaces.
    Rule 6 has its long dash, and no dash became three hyphens.  No wording
    that he removed is in the copy.
    """
    assert [rule[:3] for rule in approved_rules.RULES] == [f"{n}. " for n in range(1, 10)]
    for text in (approved_rules.OPENING, approved_rules.PLANS_WORDS, *approved_rules.RULES):
        assert text == " ".join(text.split())
    assert approved_rules.WHOLE_INSTRUCTIONS.count("\u2014") == 1
    assert approved_rules.RULE_6.count("\u2014") == 1
    assert "---" not in approved_rules.WHOLE_INSTRUCTIONS
    for removed in REMOVED:
        assert removed not in approved_rules.WHOLE_INSTRUCTIONS, removed


def test_the_opening_paragraph_is_sent_first_and_word_for_word(instructions):
    assert instructions.startswith(approved_rules.OPENING + " ")
    assert instructions.count(approved_rules.OPENING) == 1


def test_the_paragraph_about_the_plan_s_words_follows_the_opening(instructions):
    start = f"{approved_rules.OPENING} {approved_rules.PLANS_WORDS} Rules: 1. "
    assert instructions.startswith(start)


@pytest.mark.parametrize("number", range(1, 10))
def test_each_rule_is_sent_once_and_word_for_word(instructions, number):
    """One test for each rule, so that a failure says which rule differs.

    Once, because a second copy with other words would leave the model to
    choose between them.
    """
    rule = approved_rules.RULES[number - 1]
    assert instructions.count(rule) == 1, f"rule {number} is not sent as approved"


def test_the_rules_are_sent_in_order(instructions):
    places = [instructions.find(rule) for rule in approved_rules.RULES]
    assert -1 not in places
    assert places == sorted(places)


def test_rule_6_keeps_its_long_dash(instructions):
    """Rule 6 did not change.  Its dash must not become hyphens on the way."""
    assert "JSON schema \u2014 no commentary." in instructions
    assert "--" not in instructions


def test_nothing_is_sent_after_the_last_field_of_rule_9(instructions):
    """An older sentence left after the list of fields would still be an instruction."""
    assert instructions.endswith(
        'Do not turn "primary" into "confirmatory" or "secondary" into "exploratory".'
    )
    assert instructions.endswith(approved_rules.RULE_9)


def test_the_whole_of_the_instructions_is_the_approved_text_and_nothing_else(instructions):
    """Against a sentence added between two rules, before the opening, or after rule 9."""
    assert instructions == approved_rules.WHOLE_INSTRUCTIONS


@pytest.mark.parametrize("removed", sorted(REMOVED))
def test_no_removed_wording_is_sent_anywhere(request_sent, removed):
    """Both messages are searched, and the form with any description in it.

    A removed sentence could move from a rule to a description of the form,
    which a model reads as well.
    """
    everything = " ".join(
        [" ".join(m["content"].split()) for m in request_sent["messages"]]
        + [" ".join(json.dumps(request_sent["response_format"]).split())]
    )
    assert removed not in everything, REMOVED[removed]
