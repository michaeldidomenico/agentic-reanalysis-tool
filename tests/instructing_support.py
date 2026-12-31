"""How the tests search the form and the classes for a sentence that instructs the model.

`test_nothing_else_instructs_the_model.py` uses these.  A search for words
cannot find every sentence that hands the model a method or a default.  The
words below are those of the wrong versions that a reviewer wrote and of the
defaults that the instructions once gave.
"""
from __future__ import annotations

import re

from hypotheses_support import NOT_STATED

# Names by which a description could hand the model a method, as whole words.
A_METHOD = re.compile(
    r"\b(?:ols|regression|logit|logistic|probit|hc[0-3]|hac|nonrobust|robust|cluster(?:ed)?"
    r"|differences? (?:of|in) means|t-statistic|t-test|t distribution|normal approximation"
    r"|bootstrap|permutation|two-sided|one-sided)\b",
    re.IGNORECASE,
)
# Words by which a description could say what to write where the plan is silent.
ABOUT_A_SILENT_PLAN = re.compile(
    r"\b(?:default|unless|otherwise|silent|if the plan (?:gives|states|says|names) "
    r"(?:none|nothing|no)|if (?:none|not) (?:is )?(?:given|stated))\b",
    re.IGNORECASE,
)

def said_in_the_form(part, where: str):
    """Every text of the form that is not the name or the type of a field.

    The names of the fields, their types and the lists of required names say
    what a reply looks like.  Any other text is prose that the model may read as
    an instruction: a description, a title, a default, an example.
    """
    if isinstance(part, str):
        yield where, part
    elif isinstance(part, list):
        for inner in part:
            yield from said_in_the_form(inner, where)
    elif isinstance(part, dict):
        for key, value in part.items():
            if key == "properties":
                # A field may itself be named "description", so names are not keys here.
                for name, inner in value.items():
                    yield from said_in_the_form(inner, f"{where}.{name}")
            elif key not in ("type", "required"):
                yield from said_in_the_form(value, f"{where}/{key}")


def descriptions_in(schema, where: str = "class"):
    """Every description in a JSON schema that pydantic made from the classes."""
    if isinstance(schema, list):
        for inner in schema:
            yield from descriptions_in(inner, where)
    elif isinstance(schema, dict):
        for key, value in schema.items():
            if key == "description" and isinstance(value, str):
                yield where, value
            else:
                yield from descriptions_in(value, f"{where}.{key}")


def faults_of(texts) -> list[str]:
    """The texts that name a method, speak of a silent plan, or join the two fields."""
    faults = []
    for where, text in texts:
        # A description of one of the two fields may speak of its own subject.
        about_one_field = re.search(
            r"\.(?:reference_distribution|p_value_method)(?:/description)?$", where
        )
        if A_METHOD.search(text):
            faults.append(f"{where} names a method: {text}")
        if ABOUT_A_SILENT_PLAN.search(text) and NOT_STATED not in text:
            faults.append(f"{where} says what to write for a silent plan: {text}")
        if "reference distribution" in text.lower() and not about_one_field:
            faults.append(f"{where} speaks of the reference distribution: {text}")
        if re.search(r"p[-_ ]value", text, re.IGNORECASE) and "reference distribution" in text:
            faults.append(f"{where} joins the p-value and the reference distribution: {text}")
    return faults
