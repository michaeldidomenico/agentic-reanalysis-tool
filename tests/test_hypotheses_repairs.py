"""Tests of how the tool repairs a faulty list of hypotheses in the model's reply.

Some model services do not enforce the form that the tool sends.  A model may
then leave the list out, leave an item blank, or send a number where text is
wanted.  The tool keeps every answer that the model gave and marks what the
model left out.  It never refuses the summary for a fault in this list, because
the agents would then lose the models to fit as well.

Two labels must stay apart.  "not stated" is the model's word: the plan does
not give the item.  "not reported" is the tool's word: the model left the item
blank.  The tool supplies no value of its own.

The replies are made up.  No test uses the network.
"""
from __future__ import annotations

import pytest
from hypotheses_support import (
    H1,
    H2,
    H3,
    H10,
    NOT_REPORTED,
    new_project,
    reply_with,
    stand_in_model_service,
    start_one_run,
    summary_file,
)

from reanalysis_tool.spec_generator import load_spec


@pytest.fixture
def project(tmp_path, monkeypatch):
    return new_project(tmp_path, monkeypatch)


@pytest.fixture
def model_service(monkeypatch):
    return stand_in_model_service(monkeypatch)


@pytest.mark.parametrize("sent", ["absent", None, "none", "", {}, {"H1": "raises the vote"}])
def test_a_reply_with_no_list_of_hypotheses_keeps_the_rest_of_the_summary(
    project, model_service, sent,
):
    """An empty list means "the plan states none".  A missing list means nothing.

    Some model services do not enforce the form that the tool sends, and a model
    may then return no list, or something that is not a list.  The models to fit
    are still of use to the agents, so the tool keeps the summary.  It writes
    null where the list would be, and a sentence that says the model reported
    no list.  Nobody can then mistake a model that did not answer for a plan
    with no hypothesis.  The tool does not ask again: it would send the same
    request and get the same reply.
    """
    reply = reply_with(sent)
    if sent == "absent":
        del reply["hypotheses"]
    model_service.reply = reply

    summary, workspace = start_one_run(project)

    assert len(model_service.requests) == 1
    assert summary is not None
    kept = summary_file(workspace)
    assert kept["hypotheses"] is None
    assert "the model reported no list of hypotheses" in kept["hypotheses_note"].lower()
    assert [e["outcome_column"] for e in kept["estimands"]] == ["m1"]
    assert load_spec(workspace).hypotheses is None


@pytest.mark.parametrize("faulty", [
    {**H2, "statement": ""},
    {**H2, "statement": "   "},
    {**H2, "statement": None},
    {key: value for key, value in H2.items() if key != "statement"},
    {**H2, "label": "H2", "statement": ""},
    "H2: bad news lowers turnout",
    None,
])
def test_an_entry_that_states_no_hypothesis_is_dropped_and_counted(
    project, model_service, faulty,
):
    """An entry with no statement is not a hypothesis, whatever its label.

    The tool drops that entry and keeps the others, in their order.  It says in
    the summary how many entries it dropped, so that the reader knows the list
    may be short of the plan's.
    """
    model_service.reply = reply_with([H1, faulty, H3])

    summary, workspace = start_one_run(project)

    assert len(model_service.requests) == 1
    assert summary is not None
    kept = summary_file(workspace)
    assert kept["hypotheses"] == [H1, H3]
    assert "1 entry" in kept["hypotheses_note"]


@pytest.mark.parametrize(("place", "item", "blank"), [
    (0, "hypothesis_tested", ""),
    (1, "hypothesis_tested", "   "),
    (0, "test_statistic", None),
    # The reference distribution is marked as its neighbours are, in each of the
    # four ways in which a model can give nothing.
    (0, "reference_distribution", ""),
    (1, "reference_distribution", None),
    (0, "reference_distribution", "absent"),
    (1, "reference_distribution", " \t"),
    (1, "p_value_method", "absent"),
    (0, "sidedness", "absent"),
    (1, "significance_level", None),
    (0, "multiple_testing_adjustment", ""),
    (1, "confidence_interval", "absent"),
    (0, "role", "\t\n"),
])
def test_an_item_that_the_model_left_blank_is_marked_not_reported(
    project, model_service, place, item, blank,
):
    """One hypothesis has a blank where an item of its test should be.

    The tool keeps the hypothesis and writes "not reported" in the blank place.
    It does not write "not stated": only the model, which read the plan, can say
    that the plan omits the item.  It copies nothing from the other hypothesis,
    and it changes no other item.
    """
    sent = [dict(H1), dict(H3)]
    if blank == "absent":
        del sent[place][item]
    else:
        sent[place][item] = blank
    model_service.reply = reply_with(sent)

    _summary, workspace = start_one_run(project)

    wanted = [dict(H1), dict(H3)]
    wanted[place][item] = NOT_REPORTED
    assert len(model_service.requests) == 1
    assert summary_file(workspace)["hypotheses"] == wanted
    assert summary_file(workspace)["hypotheses_note"] == ""


@pytest.mark.parametrize(("sent", "kept"), [
    ("absent", [NOT_REPORTED]),
    (None, [NOT_REPORTED]),
    ([], [NOT_REPORTED]),
    (["  ", ""], [NOT_REPORTED]),
    ("turnout (M3)", ["turnout (M3)"]),
    (["turnout (M3)", " "], ["turnout (M3)"]),
    ("turnout, as recorded (M3)", ["turnout, as recorded (M3)"]),
    (["turnout (M3)", "approval (M2)", "vote (M1)"], ["turnout (M3)", "approval (M2)", "vote (M1)"]),
])
def test_outcomes_that_the_model_left_out_are_marked_not_reported(
    project, model_service, sent, kept,
):
    """The outcomes of a hypothesis are a list, and the same rule holds for it.

    A list with no outcome in it becomes ["not reported"].  A single outcome
    sent as text, and not as a list, is kept as a list of one.
    """
    entry = dict(H2)
    if sent == "absent":
        del entry["outcomes"]
    else:
        entry["outcomes"] = sent
    model_service.reply = reply_with([H1, entry])

    _summary, workspace = start_one_run(project)

    assert len(model_service.requests) == 1
    assert summary_file(workspace)["hypotheses"] == [H1, {**H2, "outcomes": kept}]


def test_small_departures_from_the_form_do_not_cost_the_summary(project, model_service):
    """A number for the level, a list for the side, a null label, a key of the model's own.

    A model service that does not enforce the form may send 0.05 as a number, a
    list of texts where one text is wanted, null for a label that the plan does
    not give, and a key that the tool never asked for.  None of these is a
    reason to lose the hypothesis, and each holds an answer.  The tool keeps the
    number as the text "0.05", joins the texts of the list with "; ", and drops
    the extra key.
    """
    entry = {
        **H1,
        "significance_level": 0.05,
        "sidedness": ["one-sided", "positive direction"],
        "label": None,
        "confidence": "high",
    }
    model_service.reply = reply_with([entry, H3])

    _summary, workspace = start_one_run(project)

    wanted = {**H1, "label": "", "sidedness": "one-sided; positive direction"}
    assert len(model_service.requests) == 1
    assert summary_file(workspace)["hypotheses"] == [wanted, H3]


def test_every_dropped_entry_is_counted_and_the_count_survives_reading(project, model_service):
    """The model sends two entries, and neither states a hypothesis.

    The list is then empty, and without the count a reader would take it for a
    plan with no hypothesis.  The count is still there when the file is read
    back.  A note that the model wrote itself is not kept: the note is the
    tool's account of what the tool did.
    """
    reply = reply_with([{**H2, "statement": ""}, {**H1, "statement": None}])
    reply["hypotheses_note"] = "All hypotheses are confirmatory."
    model_service.reply = reply

    _summary, workspace = start_one_run(project)

    assert len(model_service.requests) == 1
    assert summary_file(workspace)["hypotheses"] == []
    assert "2 entries" in summary_file(workspace)["hypotheses_note"]
    assert "confirmatory" not in summary_file(workspace)["hypotheses_note"]
    assert "2 entries" in load_spec(workspace).hypotheses_note


def test_entries_that_look_alike_are_all_kept_and_share_nothing(project, model_service):
    """Three entries have the label H1, and two of them have the same statement.

    A plan may reuse a label, or test one hypothesis twice in two roles, and the
    tool cannot know which entry is a mistake.  So it keeps all three.  The
    second entry has a blank level.  The tool marks it "not reported" and does
    not copy the level 0.05 from the entries beside it.
    """
    second = {**H10, "label": "H1", "significance_level": ""}
    third = {**H1, "role": "secondary"}
    model_service.reply = reply_with([H1, second, third])

    _summary, workspace = start_one_run(project)

    wanted = [H1, {**second, "significance_level": NOT_REPORTED}, third]
    assert summary_file(workspace)["hypotheses"] == wanted
    assert summary_file(workspace)["hypotheses_note"] == ""


@pytest.mark.parametrize(("item", "words"), [
    # A plan may test that two distributions are equal, or bound an effect.
    ("hypothesis_tested", "the two outcome distributions are equal"),
    ("reference_distribution",
     "randomization distribution from 10,000 permuted assignments within blocks"),
    # These are the model's answers, whatever we think of them.  Only a blank
    # is marked "not reported".
    ("confidence_interval", "N/A"),
    ("role", "Not Stated"),
])
def test_the_tool_keeps_the_words_that_the_model_wrote(project, model_service, item, words):
    """The tool changes no answer: it neither forces one into a fixed set nor relabels it."""
    entry = {**H10, item: words}
    model_service.reply = reply_with([entry])

    _summary, workspace = start_one_run(project)

    assert len(model_service.requests) == 1
    assert summary_file(workspace)["hypotheses"] == [entry]


def test_a_long_plan_loses_nothing(project, model_service):
    """Thirty hypotheses, one with a statement and an item of 3000 characters.

    The Metaketa I plans state more than ten hypotheses each.  The tool sets no
    limit on the number of entries or on the length of a text.
    """
    long_one = {**H1, "statement": "s" * 3000, "hypothesis_tested": "t" * 3000}
    many = [long_one] + [{**H10, "label": f"H{i}"} for i in range(2, 31)]
    model_service.reply = reply_with(many)

    _summary, workspace = start_one_run(project)

    assert len(model_service.requests) == 1
    assert summary_file(workspace)["hypotheses"] == many
