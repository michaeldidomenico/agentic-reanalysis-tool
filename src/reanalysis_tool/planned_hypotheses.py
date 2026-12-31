"""The hypotheses of a pre-analysis plan and the tests that the plan commits to.

The plan summary used to hold only the models to fit.  A pre-analysis plan also
lists hypotheses and says how each will be tested, and this module holds what
the tool needs to keep that part: the rule sent to the model, the form of one
entry, the class that reads an entry, and the repair of a faulty reply.

Two labels mark what an entry lacks, and they must not be mixed.  The model
writes "not stated" when the plan does not give an item.  The tool writes "not
reported" when the model left the item blank.  The tool never supplies a value
of its own: where a plan is silent each analyst chooses, and the researchers
study the variation among those choices.
"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

NOT_STATED = "not stated"
NOT_REPORTED = "not reported"

NO_LIST_NOTE = (
    "The model reported no list of hypotheses. "
    "This does not mean that the plan states none."
)

# The items about the test of one hypothesis.  Each is free text in the plan's
# words, because plans differ too much for a fixed set of allowed values.
TEST_ITEMS = (
    "hypothesis_tested",
    "test_statistic",
    "p_value_method",
    "sidedness",
    "significance_level",
    "multiple_testing_adjustment",
    "confidence_interval",
    "role",
)

HYPOTHESES_RULE = f"""\
9. In the field named "hypotheses", list every hypothesis that the plan states, in the \
plan's order, one entry for each. List a hypothesis whether or not the data allow its test: \
a hypothesis whose analysis is in the field named "analyses_left_out" still belongs in \
"hypotheses". If the plan states no hypothesis, for example because the study is \
exploratory, return an empty list for "hypotheses". Do not make a hypothesis from an \
outcome, a research question or an estimand that the plan does not state as a hypothesis.
Each entry records only what the plan states about that hypothesis and its test. Each entry \
has the fields listed at the end of this rule. This rule calls them the parts of the entry. \
Rules 3 and 4 do not apply here: this rule has no fallback value. Where the plan does not \
give a part, write exactly "{NOT_STATED}". The field named "outcomes" holds a list. So where \
the plan does not name the outcomes of a hypothesis, write a list that holds only \
"{NOT_STATED}". Some parts name a procedure that a plan may decline to use, such as an \
adjustment for multiple testing or a confidence interval. For such a part write "none" only \
when the plan itself says that the researchers will not use the procedure, for example "we \
make no adjustment for multiple comparisons". A plan that says nothing about an adjustment gets \
"{NOT_STATED}", not "none". Do not infer one part from another, from common practice, from \
the estimands of rule 5, or from another hypothesis. Where one sentence of the plan covers \
several hypotheses, write what that sentence states in the entry of each hypothesis that it \
covers. For example, after "all tests are two-sided at the 0.05 level", write "two-sided" \
for "sidedness" and "0.05" for "significance_level" in the entry of every hypothesis. Where the plan gives a part, write it in the plan's \
words. The fields of an entry follow, \
each with its name before the colon:
- label: the plan's name for the hypothesis, such as "H1" or "H2a". If the plan gives none, \
write a few words that say what the hypothesis is about, such as "SMS and speed of \
scheduling".
- statement: the claim about the world, in the plan's words. Plans usually state it as an \
alternative or scientific hypothesis, for example "People who are sent the SMS message will \
be quicker to schedule their appointments than people who were not assigned the SMS \
message." This is the claim that the researchers expect to hold. It is not the hypothesis \
that the test may reject.
- outcomes: the outcomes that the hypothesis is about, named as the plan names them, not as \
columns.
- hypothesis_tested: the hypothesis that the plan's test may reject, in the plan's words and \
in full detail. Where the plan says them, give the quantity that the hypothesis is about and \
the value or range of values that it gives that quantity. The plan decides both: for example \
"the ATE is zero", "the ATT is zero", "the ATE is 5", "the ATE is no smaller than 2", "no \
unit would have shown any change under treatment" (the sharp null hypothesis of no effects), \
or a set of hypothesized effects, such as "a constant effect of tau for every unit, for each \
tau from -1 to 1". If the plan names the units, arms or subgroup compared, keep those words \
here. Do not fit the plan's hypothesis to one of these examples, and do not decide what it \
is from the test statistic or from the way of getting the p-value. If the plan says only "no \
difference" or "no effect", write those words. If the plan gives the statement and never \
says what its test may reject, write "{NOT_STATED}". Do not turn the statement into a \
hypothesis of no effect.
- test_statistic: the quantity computed from the data and compared with its reference \
distribution, with any value that the plan fixes for it: for example a difference in means, \
a t-statistic with the standard error that the plan names, a Wilcoxon rank sum statistic, or \
a Stephenson rank statistic with s = 6.
- p_value_method: how the plan gets the p-value from the statistic, that is, the reference \
distribution: for example a t distribution with stated degrees of freedom, a Normal \
approximation, randomization inference with the number of draws and any blocks or clusters \
that it respects, or a bootstrap. Say whether the method rests on a large-sample \
approximation, and on which one, if the plan says so.
- sidedness: one-sided, with its direction, or two-sided. A directional statement does not \
make the test one-sided.
- significance_level: the significance level of the test, as the plan writes it, such as \
"0.05" or "5 percent". A confidence level of 95 percent does not state the level of a test.
- multiple_testing_adjustment: the procedure, and the hypotheses or outcomes that it covers, \
such as "Benjamini-Hochberg across H1 to H4".
- confidence_interval: how the plan makes a confidence interval or confidence set for this \
hypothesis, in the plan's words. If the plan says how it makes the interval, record that. \
The plan may calculate the interval directly, for example as the estimate plus or minus 1.96 \
standard errors. Or it may invert a test. If the plan promises an interval and does not say \
how, write the plan's words and add "method not stated". For an inverted \
test give the details that the plan gives: the hypothesized effects tested, the model of \
effects, the test statistic, the way of getting each p-value, and the level.
- role: the plan's own word for the standing of the hypothesis, such as confirmatory, \
exploratory, primary or secondary. Do not turn "primary" into "confirmatory" or "secondary" \
into "exploratory"."""

HYPOTHESIS_FORM: dict[str, Any] = {
    "type": "object",
    "required": ["label", "statement", "outcomes", *TEST_ITEMS],
    "additionalProperties": False,
    "properties": {
        "label": {"type": "string"},
        "statement": {"type": "string"},
        "outcomes": {"type": "array", "items": {"type": "string"}},
        **{item: {"type": "string"} for item in TEST_ITEMS},
    },
}


class PlannedHypothesis(BaseModel):
    """One hypothesis of the plan and what the plan says about its test."""
    label: str = ""
    statement: str
    outcomes: list[str] = Field(default_factory=lambda: [NOT_REPORTED])
    hypothesis_tested: str = NOT_REPORTED
    test_statistic: str = NOT_REPORTED
    p_value_method: str = NOT_REPORTED
    sidedness: str = NOT_REPORTED
    significance_level: str = NOT_REPORTED
    multiple_testing_adjustment: str = NOT_REPORTED
    confidence_interval: str = NOT_REPORTED
    role: str = NOT_REPORTED


def _text(value: Any) -> str:
    """The value as text, or "" if the model gave nothing.

    A model service that does not enforce the form may send a number, such as
    0.05 for the level, or a list of texts.  Each is an answer, so it is kept:
    the number as text, and the texts of the list joined by "; ".
    """
    if isinstance(value, list):
        return "; ".join(part for part in (_text(one) for one in value) if part)
    if value is None or isinstance(value, dict):
        return ""
    return str(value).strip()


def _outcomes(value: Any) -> list[str]:
    """The outcomes as a list of text, or the tool's mark if none was given."""
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return [NOT_REPORTED]
    given = [_text(one) for one in value]
    given = [one for one in given if one]
    return given or [NOT_REPORTED]


def _entry(raw: Any) -> dict[str, Any] | None:
    """One entry of the model's list, repaired, or None if it states no hypothesis."""
    if not isinstance(raw, dict):
        return None
    statement = raw.get("statement")
    if not isinstance(statement, str) or not statement.strip():
        return None
    entry: dict[str, Any] = {
        "label": _text(raw.get("label")),
        # The statement and the items are the plan's words.  They are kept whole.
        "statement": statement,
        "outcomes": _outcomes(raw.get("outcomes")),
    }
    for item in TEST_ITEMS:
        given = raw.get(item)
        entry[item] = given if isinstance(given, str) and given.strip() else (
            _text(given) or NOT_REPORTED
        )
    return entry


def read_hypotheses(raw: Any) -> tuple[list[dict[str, Any]] | None, str]:
    """Repair the model's list of hypotheses and say what was repaired.

    Returns the list and a note for the reader of the summary.  The list is
    None, with a note, when the model sent no list: an empty list is the model's
    report that the plan states no hypothesis, and the two must stay apart.  An
    entry with no statement is dropped, and the note counts such entries.
    """
    if not isinstance(raw, list):
        return None, NO_LIST_NOTE
    entries = [_entry(one) for one in raw]
    kept = [one for one in entries if one is not None]
    dropped = len(entries) - len(kept)
    if dropped == 0:
        return kept, ""
    noun = "entry" if dropped == 1 else "entries"
    return kept, (
        f"The tool dropped {dropped} {noun} of the model's list of hypotheses, "
        "because each stated no hypothesis. The list may be shorter than the plan's."
    )
