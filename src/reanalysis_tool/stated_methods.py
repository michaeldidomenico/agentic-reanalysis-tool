"""The estimator and the standard errors of an estimand, as the model reported them.

The plan summary records only what the plan commits to.  Where the plan names
no estimator, or says nothing about standard errors, the model is told to write
"not stated", and the tool supplies no value of its own: each analyst agent
then chooses, and the researchers study the variation among those choices.

A model service that does not enforce the form may still leave a field out, or
send null or blank text.  This module says what the tool saves then.  It is
used on a reply of the model only.  A summary file saved earlier is read as it
is, because the agents of that run read the values in it.
"""
from __future__ import annotations

from typing import Any

from reanalysis_tool.planned_hypotheses import NOT_STATED

# The kinds of standard error that rule 4 of the instructions lists, in the
# spelling of statsmodels.  The audit of the agents' code compares them as text.
KINDS_OF_STANDARD_ERROR = ("nonrobust", "HC0", "HC1", "HC2", "HC3", "cluster")

# For each field, the values whose spelling the tool knows.  A plan's own words
# for an estimator have no known spelling, so only the label is listed there.
_KNOWN_SPELLINGS = {
    "model_family": (NOT_STATED,),
    "vcov_type": (*KINDS_OF_STANDARD_ERROR, "robust", NOT_STATED),
}


def _as_saved(value: Any, known: tuple[str, ...]) -> Any:
    """The value to save for one field of one estimand."""
    if value is None:
        return NOT_STATED
    if not isinstance(value, str):
        # Not text at all.  The summary's own check refuses it, as before.
        return value
    if not value.strip():
        return NOT_STATED
    for spelling in known:
        if value.strip().lower() == spelling.lower():
            return spelling
    # Text that the tool does not know may be the plan's words for a method
    # ("wild bootstrap", "Newey-West").  Writing "not stated" over it would
    # erase a commitment of the plan, so it is kept exactly as the model sent it.
    return value


def fill_what_the_reply_left_out(reply: Any) -> Any:
    """Write "not stated" where the model gave no estimator or no standard errors.

    A missing field, null and blank text are none of them a statement of the
    plan, so each is saved as "not stated", for every estimand, and the reply
    is not refused.  A known value that differs only in capital letters or in
    the spaces around it is written in the known spelling ("hc2" becomes "HC2").
    Nothing else is changed.
    """
    if not isinstance(reply, dict) or not isinstance(reply.get("estimands"), list):
        return reply
    for estimand in reply["estimands"]:
        if isinstance(estimand, dict):
            for field, known in _KNOWN_SPELLINGS.items():
                estimand[field] = _as_saved(estimand.get(field), known)
    return reply
