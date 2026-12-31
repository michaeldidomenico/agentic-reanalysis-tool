"""Nothing in the request but the approved instructions tells the model about methods.

`test_instructions_as_approved.py` holds the system message to the text that
Jake Bowers approved.  A reviewer then wrote wrong versions of the tool that
sent that text and also sent a default somewhere else: "If the plan states no
estimator, use linear regression with robust standard errors" at the end of
the user message, a third message, a sentence after the files that describe
the data, a sentence in the note under a plan that was cut, and descriptions
in the form such as "Linear regression unless the plan says otherwise".  A
model reads all of these.

So the tests here say what the rest of the request holds.  The user message is
compared whole.  A description in the form is allowed, and so is one in the
classes that read the reply, which a later writer may send as the form.  But
no description may name an estimator or a kind of standard error, say what to
write for a silent plan other than "not stated", or say that the way of getting
the p-value is the reference distribution.  A search for words cannot find
every such sentence.  The words below are those of the wrong versions and of
the defaults that the instructions once gave.

Most tests here are guards: they pass before the implementation and after it.
The docstring of each test says which it is.
"""
from __future__ import annotations

import json
import re

import approved_rules
import pytest
from hypotheses_support import (
    H1,
    NOT_STATED,
    SCHEMA,
    new_project,
    reply_with,
    stand_in_model_service,
    start_one_run,
    user_message_for,
)

from reanalysis_tool import spec_generator
from reanalysis_tool.planned_hypotheses import HYPOTHESES_RULE, PlannedHypothesis
from reanalysis_tool.spec_generator import AnalysisSpec, EstimandSpec

# The heading that the tool writes above the summary of the data files.
DATA_HEADING = (
    '## Data Schema Summary ("nunique_file" and "missing_rows_file" from every row; '
    'the other numbers from "rows_used" of the "total_rows" rows of each file)\n'
)
CUT_NOTE = "[plan text truncated; remaining content not shown]"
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
# Three descriptions in the class of an estimand use such a word, and each is
# allowed as it stands here and in no other wording.  The first two say what the
# field holds and give "not stated" for a silent plan.  The third names the value
# "cluster" of rule 4, which is the model's report and not a default.
ALLOWED = {
    "model_family": "The estimator that the plan states, in the plan's words, or 'not stated'",
    "vcov_type": (
        "The kind of standard error that the plan states; 'robust' if the plan asks "
        "for robust standard errors of no named kind; 'not stated' if it says nothing"
    ),
    "cluster_variable": "Cluster variable when vcov_type == 'cluster'",
}


@pytest.fixture
def project(tmp_path, monkeypatch):
    return new_project(tmp_path, monkeypatch)


@pytest.fixture
def model_service(monkeypatch):
    return stand_in_model_service(monkeypatch)


@pytest.fixture
def request_sent(project, model_service) -> dict:
    """What the tool sent for one run of the made-up project.

    The project has an empty plan and no files that describe the data, so the
    user message holds only what the tool itself writes around the data.
    """
    model_service.reply = reply_with([H1])
    start_one_run(project)
    return model_service.requests[0]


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


def test_the_search_finds_each_description_that_a_reviewer_s_wrong_version_sent():
    """A guard on the search itself.  It passes before and after the implementation.

    Each text below was sent by a wrong version that passed the earlier tests.
    The last three are allowed descriptions, and the search must not find them.
    """
    wrong = [
        ("form/description",
         "Where the plan is silent, fill in linear regression and a Normal approximation."),
        ("form.hypotheses[].test_statistic/description",
         "The statistic; a t-statistic if the plan gives none."),
        ("form.hypotheses/description",
         "p_value_method is the same thing as the reference distribution; fill both alike."),
        ("form.estimands[].model_family/description",
         "Linear regression unless the plan says otherwise."),
        ("class.p_value_method",
         "How the plan gets the p-value, i.e. the reference distribution; Normal by default"),
        ("form.estimands[].model_family/default", "OLS"),
    ]
    for one in wrong:
        assert faults_of([one]) != [], one
    fine = [
        ("class.notes", "The analysis, in the plan's own words"),
        ("class.model_family", "The estimator that the plan states, or 'not stated' if none"),
        ("form.hypotheses[].reference_distribution/description",
         "The reference distribution, in the plan's words"),
    ]
    assert faults_of(fine) == []


def test_the_user_message_holds_two_headings_and_the_data_and_no_sentence(request_sent):
    """A guard.  Against a default that moved from a rule to the user message.

    Wrong versions added to the user message a default estimator, a default
    reference distribution, the earlier rule 2, and a line before the plan that
    told the model to guess where the plan is silent.
    """
    (user,) = [m["content"] for m in request_sent["messages"] if m["role"] == "user"]
    assert user.count(DATA_HEADING) == 1
    before, after = user.split(DATA_HEADING)
    # The plan of the made-up project is empty.
    assert before == "## Plan Extraction (markdown)\n\n\n"
    # Everything after the heading is the summary of the data, one JSON object.
    assert set(json.loads(after)) == {"n_files", "files"}


def test_the_request_holds_one_system_message_one_user_message_and_the_form(request_sent):
    """A guard.  Against an instruction in a third message or in a new part of the request."""
    assert set(request_sent) == {
        "model", "temperature", "max_tokens", "messages", "response_format",
    }
    assert [m["role"] for m in request_sent["messages"]] == ["system", "user"]
    assert all(set(m) == {"role", "content"} for m in request_sent["messages"])
    assert set(request_sent["response_format"]) == {"type", "json_schema"}
    assert request_sent["response_format"]["json_schema"]["name"] == "analysis_spec"


def test_the_tool_adds_no_sentence_after_the_files_that_describe_the_data(
    project, model_service,
):
    """A guard.  Against an instruction sent only when the researcher gave such files.

    The made-up project of the other tests has none.  The message is compared whole.
    """
    user = user_message_for(project, model_service, "The plan.", "WHAT THE FILES SAY")
    assert user == (
        "## Plan Extraction (markdown)\nThe plan.\n\n"
        + DATA_HEADING + spec_generator.format_schema_summary(SCHEMA) + "\n"
        + "\nWHAT THE FILES SAY"
    )


def test_a_plan_that_is_cut_gets_the_tool_s_note_and_no_instruction(project, model_service):
    """A guard.  Against an instruction in the note that the tool writes under a long plan.

    The tool sends the first 8000 characters of a plan, to the end of a line,
    and says that it cut the plan.  A wrong version added "fill in the rest
    from common practice" to that note.
    """
    plan = "one line of the plan\n" * 500
    kept = plan[:8000].rsplit("\n", 1)[0]
    user = user_message_for(project, model_service, plan, "")
    before, _after = user.split(DATA_HEADING)
    assert before == f"## Plan Extraction (markdown)\n{kept}\n\n{CUT_NOTE}\n\n"


def test_no_text_in_the_form_names_a_method_or_fills_a_silent_plan(request_sent):
    """A guard.  The form that is sent, with the name and any description beside it.

    A description is allowed.  One that names an estimator or a kind of
    standard error, or says what to write for a silent plan other than "not
    stated", is a default again.  A "default" in the form is the plainest such
    text, so any that is there must be "not stated".
    """
    form = request_sent["response_format"]["json_schema"]
    texts = [one for one in said_in_the_form(form, "form") if one != ("form/name", "analysis_spec")]
    assert faults_of(texts) == []
    defaults = [text for where, text in texts if where.endswith("/default")]
    assert [text for text in defaults if text != NOT_STATED] == []


def test_no_description_in_the_classes_names_a_method_or_fills_a_silent_plan():
    """This fails until the descriptions say "the plan states".

    The classes that read the reply describe some fields, and pydantic can
    turn those descriptions into a form.  Jake Bowers wrote "the plan states"
    for "the plan names" throughout: a plan states an estimator.  The three
    allowed descriptions are compared word for word and the others are searched.
    """
    for name, text in ALLOWED.items():
        assert EstimandSpec.model_fields[name].description == text, name
    described = list(descriptions_in(AnalysisSpec.model_json_schema()))
    assert len(described) > len(ALLOWED)
    for _where, text in described:
        assert "the plan names" not in text
        assert "plan does not name" not in text
    others = [one for one in described if one[1] not in ALLOWED.values()]
    assert faults_of(others) == []


def test_nothing_describes_the_p_value_s_method_as_the_reference_distribution(request_sent):
    """This fails until an entry has both fields.  The form and the class are both read.

    The earlier rule said: "how the plan gets the p-value from the statistic,
    that is, the reference distribution".  Jake Bowers separated the two.  The
    rule that is sent is compared with his text elsewhere.  Here no description
    of either field, in the form or in the class, may put them together again.
    """
    entry = request_sent["response_format"]["json_schema"]["schema"]["properties"][
        "hypotheses"
    ]["items"]["properties"]
    for name in ("reference_distribution", "p_value_method"):
        assert name in entry, f"the form has no `{name}`"
        assert name in PlannedHypothesis.model_fields, f"the class has no `{name}`"
    in_the_form = said_in_the_form(request_sent["response_format"], "form")
    in_the_class = descriptions_in(PlannedHypothesis.model_json_schema())
    for where, text in [*in_the_form, *in_the_class]:
        one_line = " ".join(text.split()).lower()
        assert "that is, the reference distribution" not in one_line, where
        assert "is the reference distribution" not in one_line, where
        assert "same thing as the reference distribution" not in one_line, where
    about_the_method = PlannedHypothesis.model_fields["p_value_method"].description or ""
    assert "reference distribution" not in about_the_method.lower()


def test_each_constant_holds_its_own_part_of_the_approved_text():
    """Rule 9 is whole in `HYPOTHESES_RULE`, and the whole text is in one constant.

    Rules 1 to 8 stay in `spec_generator.py` and rule 9 stays in
    `planned_hypotheses.py`.  A wrong version kept rule 9 as far as
    `p_value_method` in `HYPOTHESES_RULE` and wrote the later fields in the
    other file.  The request was right, and a later writer who read
    `HYPOTHESES_RULE` as the rule about hypotheses would have read half of it.
    """
    assert " ".join(HYPOTHESES_RULE.split()) == approved_rules.RULE_9
    whole = " ".join(spec_generator._SPEC_EXTRACTION_SYSTEM.split())
    assert whole == approved_rules.WHOLE_INSTRUCTIONS
