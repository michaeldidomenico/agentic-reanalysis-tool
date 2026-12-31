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
    # What the statistic is compared with.  It stands between the statistic and
    # the p-value, as it does in a test, and it is never filled from either.
    "reference_distribution",
    "p_value_method",
    "sidedness",
    "significance_level",
    "multiple_testing_adjustment",
    "confidence_interval",
    "role",
)

# Rule 9 of the instructions.  Jake Bowers read and approved this text on
# 2026-12-31, and tests/approved_rules.py holds a copy that the tests compare it
# with.  Change no word of it without him.  A blank line ends each paragraph and
# each field of the list, and the model is sent those blank lines.  A line that
# ends in a backslash runs on into the next.
HYPOTHESES_RULE = """\
9. In the field named "hypotheses", return a list with one entry for each hypothesis that the \
plan states, in the plan's order. An entry is one JSON object that describes one hypothesis and \
the test that the plan commits to for it. List a hypothesis whether or not the data allow its \
test: a hypothesis whose analysis is in the field named "analyses_left_out" still belongs in \
"hypotheses". If the plan states no hypothesis, for example because the study is exploratory, \
return an empty list for "hypotheses". Do not make a hypothesis from an outcome, a research \
question or an estimand that the plan does not state as a hypothesis.

An entry holds only what the plan states about its one hypothesis and about the test of that \
hypothesis. Each entry has the fields listed at the end of this rule. Where the plan does not \
say what belongs in a field, write exactly "not stated" in that field. The field "label" is the \
one exception, as its description below says. The field named "outcomes" holds a list. So where \
the plan does not say which outcomes a hypothesis is about, write a list that holds only "not \
stated". Some fields name a procedure that a plan may decline to use, such as an adjustment for \
multiple testing or a confidence interval. For such a field write "none" only when the plan \
itself says that the researchers will not use the procedure, for example "we make no adjustment \
for multiple comparisons". A plan that says nothing about an adjustment gets "not stated", not \
"none". Do not infer what belongs in one field from another field, from common practice, from \
the estimands of rule 5, or from another hypothesis. There is one exception: you may work out a \
significance level from a confidence level, as the entry for "significance_level" says. Where \
one sentence of the plan covers several hypotheses, write what that sentence states in the entry \
of each hypothesis that it covers. For example, after "all tests are two-sided at the 0.05 \
level", write "two-sided" for "sidedness" and "0.05" for "significance_level" in the entry of \
every hypothesis. Where the plan says what belongs in a field, write the plan's own words in \
that field. The fields of an entry follow, each with its name before the colon:

- label: the plan's name for the hypothesis, such as "H1" or "H2a". If the plan gives none, \
write a few words that say what the hypothesis is about, such as "SMS and speed of scheduling".

- statement: the claim about the world, in the plan's words. Plans usually state it as an \
alternative or scientific hypothesis, for example "People who are sent the SMS message will be \
quicker to schedule their appointments than people who were not assigned the SMS message." This \
is the claim that the researchers expect to hold. It is not the null hypothesis. Write the null \
hypothesis in "hypothesis_tested".

- outcomes: the outcomes that the hypothesis is about, under the names that the plan uses, not \
as columns.

- hypothesis_tested: the null hypothesis that the researchers will test, written in the plan's \
words and in full detail. The researchers calculate the p-value as if this hypothesis were true. \
They reject it when the p-value is smaller than their significance level. It is usually opposed \
to the "statement" field above. It is not always a hypothesis of no effect. Where the plan \
states them, write which quantity the hypothesis is about, and which value or range of values \
the hypothesis claims for that quantity. Examples are "the ATE is zero", "the ATT is zero", "the \
ATE is 5", "the ATE is no smaller than 2", "no unit would have shown any change under treatment" \
(the sharp null hypothesis of no effects), and a set of hypothesized effects such as "a constant \
effect of tau for every unit, for each tau from -1 to 1". If the plan says which units, arms or \
subgroups the researchers compare, keep those words here. Do not replace the plan's hypothesis \
with one of these examples. Do not work out the hypothesis from the test statistic or from the \
way of calculating the p-value. If the plan says only "no difference" or "no effect", write \
those words. If the plan gives the statement and never states a null hypothesis, write "not \
stated".

- test_statistic: the number that the researchers compute from the data and then compare with \
the reference distribution. Some examples are a difference in means, a t-statistic, an \
M-statistic with a Huber score function, a Wilcoxon rank sum statistic, and a Stephenson rank \
statistic. There are many others. If the plan fixes a parameter of the statistic, such as s for \
a Stephenson rank statistic, write its value.

- reference_distribution: the distribution of the test statistic when the hypothesis in \
"hypothesis_tested" is true. The researchers compare the observed test statistic with this \
distribution. Some plans for testing a given hypothesis use a parametric distribution that rests \
on assumptions about large samples, among other assumptions: for example a t distribution with \
stated degrees of freedom, a Normal approximation or a chi-squared approximation. Other plans \
for testing a given hypothesis use a non-parametric distribution. The researchers may generate \
that distribution from the design of the study. Every possible assignment gives them the exact \
distribution. A sample of permuted assignments gives them an approximation. Or they may use a \
bootstrap distribution if they are testing hypotheses about populations using a sample. If the \
plan says which assumptions or approximations the distribution rests on, write that too. If the \
plan gives the number of permuted assignments, write it. If the plan says that the researchers \
permute within blocks or permute whole clusters, write that.

- p_value_method: how the researchers will calculate the p-value from the test statistic and its \
reference distribution, in the plan's words. If the plan gives a formula, such as 2*min(upper_p, \
lower_p) for a permutation distribution, write the formula. If the plan says only which software \
the researchers will use, such as "We will use the reg command in Stata", write those words and \
do not add what the software does by default. If the plan says that the researchers will reject \
the hypothesis of no effect when a confidence interval excludes zero, write that.

- sidedness: whether the researchers plan a two-sided test or a one-sided test. For a one-sided \
test, write its direction too. Write this only from what the plan says about the test. The words \
in "statement" may predict a direction, for example "will be quicker". That prediction does not \
tell you that the test should be one-sided.

- significance_level: the significance level of the test, as the plan writes it, such as "0.05" \
or "5 percent". If the plan gives only a confidence level, write the significance level that it \
implies, followed by the plan's words. For example: 0.05, implied by "95 percent confidence \
intervals".

- multiple_testing_adjustment: the procedure, and the hypotheses or outcomes that it covers, \
such as "Benjamini-Hochberg across H1 to H4".

- confidence_interval: how the researchers will make a confidence interval or confidence set for \
this hypothesis, in the plan's words. They may calculate the interval directly. One example is \
the estimate plus or minus 1.96 standard errors. Or they may invert a test. For an inverted test \
write the details that the plan gives: the hypothesized effects tested, the model of effects, \
the test statistic, the way of calculating each p-value, and the level. If the plan promises an \
interval and does not say how the researchers will make it, write the plan's words and add \
"method not stated".

- role: the plan's own word for the standing of the hypothesis, such as confirmatory, \
exploratory, primary or secondary. Do not turn "primary" into "confirmatory" or "secondary" into \
"exploratory"."""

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
    # A summary saved before this field existed has no value for it, and reads
    # "not reported": nobody asked that model for a reference distribution.
    reference_distribution: str = NOT_REPORTED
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
