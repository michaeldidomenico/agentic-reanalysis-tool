"""The language model is told to use the plan's words, before any numbered rule.

Jake Bowers asked for this.  A summary that paraphrases the plan hides the
choices that the model made when it read the plan.  A summary in the plan's own
words, with a quotation beside each interpretation, lets a person check the
model's reading against the plan.

The advice once sat only inside rule 9, the rule about hypotheses.  It holds for
every rule, so it must come before rule 1.

A unit test cannot check what a language model does with these sentences.  The
tests here check that the tool sends them, where they sit, and that no other
sentence stands between the opening paragraph and the rules.  A person has to
read the sentences themselves.

Jake Bowers later approved two more sentences for the same paragraph.  They
say that a field for which a rule gives a list of values takes one of the
listed values.
"""

from __future__ import annotations

from hypotheses_support import H1, new_project, reply_with, stand_in_model_service, start_one_run

USE_THE_PLANS_WORDS = (
    "Whatever you record from the plan, record it in the plan's own words wherever the "
    "plan gives them."
)
# Between the two, as approved later: a field with a list of values takes one of them.
A_LISTED_VALUE_IS_WRITTEN_AS_LISTED = (
    "Some rules below give a list of values. For those fields, write one of the listed values."
)
QUOTE_FOR_EACH_INTERPRETATION = (
    "When you interpret the plan, quote the words of the plan that support your "
    'interpretation in the field named "decision_notes", and say which outcome or '
    "hypothesis the quotation is about."
)
# The opening paragraph as Jake Bowers rewrote it ends with these words.
END_OF_THE_OPENING = "in each field of that object."
START_OF_THE_RULES = " Rules: 1. Where a field asks for a column"
START_OF_RULE_9 = '9. In the field named "hypotheses"'
REMINDER_IN_RULE_9 = (
    "Where the plan says what belongs in a field, write the plan's own words in that field."
)


def instructions_sent(tmp_path, monkeypatch) -> str:
    """The instructions in the request that the tool really sends, on one line.

    Reading the constant in `spec_generator` would not do: the tool could hold
    the sentences there and still send the model something else.
    """
    project = new_project(tmp_path, monkeypatch)
    model_service = stand_in_model_service(monkeypatch)
    model_service.reply = reply_with([H1])
    start_one_run(project)
    (system,) = [m for m in model_service.requests[0]["messages"] if m["role"] == "system"]
    return " ".join(system["content"].split())


def test_the_approved_sentences_alone_stand_between_the_opening_and_the_rules(
    tmp_path, monkeypatch,
):
    """Nothing before or after them may narrow them to one rule or take them back.

    The paragraph holds the two sentences about the plan's words and, between
    them, the two about a field with a list of values.
    """
    sent = instructions_sent(tmp_path, monkeypatch)
    assert sent.count(END_OF_THE_OPENING) == 1
    assert sent.count(START_OF_THE_RULES) == 1
    between = sent.split(END_OF_THE_OPENING)[1].split(START_OF_THE_RULES)[0]
    assert between.strip() == (
        f"{USE_THE_PLANS_WORDS} {A_LISTED_VALUE_IS_WRITTEN_AS_LISTED} "
        f"{QUOTE_FOR_EACH_INTERPRETATION}"
    )


def test_each_sentence_is_sent_once(tmp_path, monkeypatch):
    """A second copy further down could differ from the first after an edit."""
    sent = instructions_sent(tmp_path, monkeypatch)
    assert sent.count(USE_THE_PLANS_WORDS) == 1
    assert sent.count(A_LISTED_VALUE_IS_WRITTEN_AS_LISTED) == 1
    assert sent.count(QUOTE_FOR_EACH_INTERPRETATION) == 1


def test_rule_9_keeps_its_own_reminder(tmp_path, monkeypatch):
    sent = instructions_sent(tmp_path, monkeypatch)
    assert sent.count(START_OF_RULE_9) == 1
    assert sent.count(REMINDER_IN_RULE_9) == 1
    # Rule 9 is the last rule, and its list of fields comes after the reminder.
    after_rule_9_starts = sent.split(START_OF_RULE_9)[1]
    assert REMINDER_IN_RULE_9 in after_rule_9_starts.split("- label:")[0]
