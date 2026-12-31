"""The language model is told to use the plan's words, before any numbered rule.

Jake Bowers asked for this.  A summary that paraphrases the plan hides the
choices that the model made when it read the plan.  A summary in the plan's own
words, with a quotation beside each interpretation, lets a person check the
model's reading against the plan.

The advice once sat only inside rule 9, the rule about hypotheses.  It holds for
every rule, so it must come before rule 1.

A unit test cannot check what a language model does with these sentences.  It
can check only that the tool sends them, and where.  A person has to read them.
"""

from __future__ import annotations

from reanalysis_tool.spec_generator import _SPEC_EXTRACTION_SYSTEM

# One line of text, so that a rewrap of the source does not fail the test.
TOLD = " ".join(_SPEC_EXTRACTION_SYSTEM.split())

USE_THE_PLANS_WORDS = (
    "Whatever you record from the plan, record it in the plan's own words wherever the "
    "plan gives them."
)
QUOTE_FOR_EACH_INTERPRETATION = (
    "When you interpret the plan, quote the words of the plan that support your "
    'interpretation in the field named "decision_notes", and say which outcome or '
    "hypothesis the quotation is about."
)


def test_the_model_is_told_to_use_the_plan_s_words():
    assert TOLD.count(USE_THE_PLANS_WORDS) == 1


def test_the_model_is_told_to_quote_the_plan_for_each_interpretation():
    assert TOLD.count(QUOTE_FOR_EACH_INTERPRETATION) == 1


def test_both_sentences_come_before_rule_1_so_that_they_cover_every_rule():
    rule_1 = TOLD.index("1. Every column you reference")
    assert TOLD.index(USE_THE_PLANS_WORDS) < TOLD.index(QUOTE_FOR_EACH_INTERPRETATION) < rule_1


def test_rule_9_keeps_its_own_reminder():
    """Rule 9 forbids the fallback values of rules 3 and 4, so it repeats the advice."""
    rule_9 = TOLD[TOLD.index('9. In the field named "hypotheses"'):]
    assert "Where the plan gives a part, write it in the plan's words." in rule_9
