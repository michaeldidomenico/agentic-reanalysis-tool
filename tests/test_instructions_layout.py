"""The instructions reach the model in paragraphs, and in the approved characters.

`test_instructions_as_approved.py` compares the words that are sent with the
words that Jake Bowers approved, after every run of spaces and line breaks is
made one space.  That comparison cannot see two things, and he decided both.

The first is the layout.  A blank line separates the opening paragraph, the
paragraph about the plan's words, the line "Rules:" and each of rules 1 to 9.
The second paragraph of rule 9 starts after a blank line.  Each field of rule
9's list starts a line of its own with "- ", the name of the field and a
colon.  A model reads the list of fields against the form, so a list that ran
on in one paragraph would be harder to read against it.  Inside a paragraph
the lines may be joined, and the fields may follow each other with or without
a blank line between them.

The second is the characters.  Python counts a no-break space among the
spaces, so the comparison of words takes "The<U+00A0>estimator" for "The
estimator".  The approved text is printable ASCII with one long dash in rule 6.

Every test here reads the system message of the request that the tool sends.
"""
from __future__ import annotations

import re

import approved_rules
import pytest
from hypotheses_support import (
    H1,
    ITEMS,
    new_project,
    reply_with,
    stand_in_model_service,
    start_one_run,
)

ORDER = ["label", "statement", "outcomes", *ITEMS]
# Rule 9 is three parts: a paragraph, a second paragraph, and the list of fields.
SECOND_PARAGRAPH = approved_rules.RULE_9.index(" An entry holds only ")
LIST_OF_FIELDS = approved_rules.RULE_9.index(" - label: ")
PARAGRAPHS_BEFORE_THE_FIELDS = [
    approved_rules.OPENING,
    approved_rules.PLANS_WORDS,
    "Rules:",
    *approved_rules.RULES[:8],
    approved_rules.RULE_9[:SECOND_PARAGRAPH],
    approved_rules.RULE_9[SECOND_PARAGRAPH + 1 : LIST_OF_FIELDS],
]


@pytest.fixture
def system_message(tmp_path, monkeypatch) -> str:
    """The system message that was sent, character for character."""
    project = new_project(tmp_path, monkeypatch)
    model_service = stand_in_model_service(monkeypatch)
    model_service.reply = reply_with([H1])
    start_one_run(project)
    (system,) = [m for m in model_service.requests[0]["messages"] if m["role"] == "system"]
    return system["content"]


def before_the_fields(system_message: str) -> str:
    """The message up to the line of the first field of rule 9."""
    assert system_message.count("\n- label: ") == 1, "no line starts with `- label: `"
    return system_message.split("\n- label: ")[0]


def test_the_tests_own_division_of_rule_9_is_the_approved_one():
    """A guard on the constants above.  It passes before and after the implementation."""
    assert approved_rules.RULE_9[SECOND_PARAGRAPH + 1 :].startswith("An entry holds only what")
    assert PARAGRAPHS_BEFORE_THE_FIELDS[-1].endswith("each with its name before the colon:")
    assert approved_rules.RULE_9[LIST_OF_FIELDS + 1 :].startswith("- label: the plan's name")
    assert len(PARAGRAPHS_BEFORE_THE_FIELDS) == 13


def test_one_blank_line_separates_the_opening_the_plan_s_words_rules_and_each_rule(
    system_message,
):
    """Thirteen paragraphs stand before the list of fields, each as approved.

    The message is cut at every blank line.  A rule that followed the rule
    before it on the next line would leave fewer pieces.  Two blank lines in
    one place would leave a piece that starts with a line break.  The words of
    each piece are compared after its lines are joined.
    """
    pieces = re.split(r"\n[ \t]*\n", before_the_fields(system_message).rstrip("\n"))
    assert [piece for piece in pieces if piece != piece.strip("\n")] == []
    assert [" ".join(piece.split()) for piece in pieces] == PARAGRAPHS_BEFORE_THE_FIELDS


def test_the_second_paragraph_of_rule_9_starts_after_a_blank_line(system_message):
    """ "An entry holds only ..." says what every field of an entry may hold.

    Run on after the first paragraph it would read as one more sentence about
    which hypotheses to list.
    """
    assert system_message.count("\n\nAn entry holds only what the plan states") == 1


def test_each_field_of_rule_9_starts_a_line_of_its_own_in_the_approved_order(system_message):
    """Twelve lines start with "- ", a name and a colon, and no other line starts so.

    The names are those of the form, in the order of the form.
    """
    assert re.findall(r"^- (\w+): ", system_message, re.MULTILINE) == ORDER
    dashed = [line for line in system_message.splitlines() if line.lstrip().startswith("-")]
    assert len(dashed) == len(ORDER)
    # No field is run on after the field before it in one line.
    for name in ORDER:
        assert system_message.count(f"- {name}: ") == 1, name


def test_each_field_ends_before_the_next_field_s_line(system_message):
    """The words between two names are the approved words for the first of them.

    This would fail if a sentence of one field stood under the name of another.
    """
    items = re.split(r"^- ", system_message, flags=re.MULTILINE)[1:]
    sent = [" ".join(item.split()) for item in items]
    approved = approved_rules.RULE_9[LIST_OF_FIELDS + 3 :].split(" - ")
    assert len(approved) == len(ORDER)
    assert sent == approved


def test_the_message_starts_with_the_opening_and_ends_with_the_last_field(system_message):
    """No blank line or space stands before the first word or after the last."""
    assert system_message == system_message.strip()
    assert system_message.startswith("You read the pre-analysis plan of a study")
    assert system_message.endswith('or "secondary" into "exploratory".')


def test_the_system_message_holds_no_character_outside_the_approved_ones(system_message):
    """Against a space or a quotation mark that only looks like the approved one.

    A reviewer's wrong version sent a no-break space (U+00A0) in rule 3 and
    passed every comparison of words.  Another sent curly quotation marks.
    """
    odd = sorted({c for c in system_message if not (" " <= c <= "~" or c in "\n\u2014")})
    assert odd == [], [hex(ord(c)) for c in odd]
    assert system_message.count("\u2014") == 1
    assert "JSON schema \u2014 no commentary." in system_message
