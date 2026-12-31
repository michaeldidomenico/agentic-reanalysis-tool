"""Tests that the final report shows why an agent left an analysis out.

An agent may leave out an analysis that the data do not allow.  It then writes the
analysis and its reason in `output/results.json`, and the tool keeps both in the
run's `output/run_result.json`.  Until now `reanalysis synthesize` read neither.
A researcher who read `final_report.md` saw fewer estimates for an outcome and
could not see why.

The design, as Jake Bowers stated it: a run with no analysis is acceptable as long
as it has a good explanation.  An explanation that nobody can read explains
nothing, so the report and `summary.json` must hold each reason, whole, beside the
name of the run that gave it.

`synthesize` returns the summary (written to `summary.json`) and the text of the
report (written to `final_report.md`).  These tests check both.  No test uses the
network or starts a real agent.

Two things here are choices of layout and not requirements.  The report names a
run and lists that run's entries under the name.  It prints each entry on one
line, so that a line break in an agent's text cannot start a heading or end the
list.  The summary keeps every reason exactly as the agent wrote it.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from reanalysis_tool.config import (
    Config,
    ExecutionConfig,
    InputConfig,
    LLMConfig,
    OutputConfig,
    ResearcherSimulationConfig,
    ValidationConfig,
)
from reanalysis_tool.opencode_runner import run_opencode
from reanalysis_tool.synthesizer import synthesize

HEADING = "## Analyses Left Out"
NOTHING_LEFT_OUT = "No accepted run left an analysis out."

TURNOUT = {
    "outcome": "m1",
    "estimate": 0.04,
    "standard_error": 0.02,
    "p_value": 0.05,
    "n_analytic": 400,
    "confidence_interval": [0.0, 0.08],
    "model_summary": "OLS with HC2",
    "estimand": "H1: effect of the information on turnout",
    # A real run records its choices, and the report then has more parts.
    "decision_notes": ["Used HC2 standard errors."],
}
NO_COLUMN_FOR_EQ13 = {
    "analysis": "H10: effect of the information on the answer to question Eq13",
    "reason": "No column of the data holds the answers to Eq13.",
}
NO_BLOCKS = {
    "analysis": "H3: effect of the information on turnout, within blocks",
    "reason": "The plan assigns treatment within blocks, and no column records the blocks.",
}
REPEATED_IDS = {
    "analysis": "H5: effect of the information on vote choice",
    "reason": "The plan expects one row per respondent, and 37 of 400 IDs occur twice.",
}
TREATMENT_CONSTANT = {
    "analysis": "H1: effect of the information on turnout",
    "reason": "The column treat is 0 in all 400 rows, so there is nothing to compare.",
}


@pytest.fixture()
def config(tmp_path: Path) -> Config:
    """Settings of a project whose runs are in tmp_path/ai_work/runs."""
    return Config(
        schema_version="1.0",
        project_name="test",
        input=InputConfig(
            analysis_plan_dir=str(tmp_path / "analysis_plan"),
            raw_data_dir=str(tmp_path / "raw_data"),
            metadata_dir=str(tmp_path / "metadata"),
        ),
        output=OutputConfig(ai_work_dir=str(tmp_path / "ai_work")),
        researcher_simulation=ResearcherSimulationConfig(),
        llm=LLMConfig(provider="openrouter", plan_model="any", code_model="any"),
        execution=ExecutionConfig(),
        validation=ValidationConfig(),
    )


def keep_run(tmp_path: Path, run: str, results, left_out, status: str = "accepted") -> None:
    """Write the file that the tool keeps for one finished run."""
    output = tmp_path / "ai_work" / "runs" / run / "output"
    output.mkdir(parents=True)
    kept = {
        "schema_version": "1.0",
        "run_id": run,
        "validation_status": status,
        "primary_results": results,
        "error": None if status == "accepted" else "Plan conformance failed",
    }
    # `...` stands for a file written before this change, with no such list.
    if left_out is not ...:
        kept["analyses_left_out"] = left_out
    (output / "run_result.json").write_text(json.dumps(kept), encoding="utf-8")


def section(report: str) -> str:
    """The part of the report under the heading, up to the next heading of its level."""
    assert report.count(HEADING + "\n") == 1
    after = report.split(HEADING + "\n", 1)[1]
    return after.split("\n## ", 1)[0]


def one_line(text: str) -> str:
    """The text with each run of spaces and line breaks made one space."""
    return " ".join(text.split())


# ---- The reasons reach the summary and the report -------------------------------


def test_each_reason_is_in_the_summary_and_in_the_report_beside_its_run(tmp_path, config):
    """Four agents finished.  One left out three analyses, two left out one, one none.

    The reader must learn which run gave which reason, and which reason goes
    with which analysis.  Agents name an analysis in their own words and nothing
    can match the names, so the report lists each run's entries and merges none.
    """
    keep_run(tmp_path, "run_0001", [TURNOUT], [NO_COLUMN_FOR_EQ13, NO_BLOCKS, REPEATED_IDS])
    keep_run(tmp_path, "run_0002", [TURNOUT], [])
    keep_run(tmp_path, "run_0003", [TURNOUT], [NO_COLUMN_FOR_EQ13])
    keep_run(tmp_path, "run_0004", [TURNOUT], [REPEATED_IDS])

    summary, report = synthesize(config)

    assert summary["analyses_left_out"] == {
        "run_0001": [NO_COLUMN_FOR_EQ13, NO_BLOCKS, REPEATED_IDS],
        "run_0003": [NO_COLUMN_FOR_EQ13],
        "run_0004": [REPEATED_IDS],
    }
    shown = section(report)
    assert NOTHING_LEFT_OUT not in shown
    # Under run 1: each analysis, then its own reason, in the agent's order.
    places = [shown.index("run_0001")]
    for entry in (NO_COLUMN_FOR_EQ13, NO_BLOCKS, REPEATED_IDS):
        places += [shown.index(entry["analysis"]), shown.index(entry["reason"])]
    places.append(shown.index("run_0003"))
    assert places == sorted(places)
    # Run 3 gave the reason for H10 again, and run 4 the reason for H5.
    third, fourth = shown.index("run_0003"), shown.index("run_0004")
    assert third < shown.rindex(NO_COLUMN_FOR_EQ13["reason"]) < fourth
    assert fourth < shown.rindex(REPEATED_IDS["reason"])
    assert shown.count(NO_COLUMN_FOR_EQ13["reason"]) == 2
    assert shown.count(REPEATED_IDS["reason"]) == 2
    # A run that left an analysis out still gives its estimate of turnout.
    (turnout,) = summary["estimates_by_outcome"].values()
    assert turnout["count"] == 4


def test_a_long_reason_and_a_long_name_are_shown_whole(tmp_path, config):
    """The reason holds the numbers that support it, so the report cuts nothing.

    Other parts of the report cut a note at 240 characters.  This reason has
    more than 3000.  It and the name of the analysis also have a line break, the
    character `|` and an accent.  The report keeps every word.
    """
    numbers = "; ".join(f"block {block}: {block * 3} of {block * 7} rows missing" for block in range(1, 101))
    long_reason = (
        "Too much of the outcome m9 is missing in the d\u00e9partement of Borgou.\nBy block | missing: "
        + numbers + ". The plan does not say how to treat missing outcomes."
    )
    long_name = "H7: effect of the information on m9,\n## among " + ", ".join(
        f"voters of commune {commune}" for commune in range(1, 11)
    )
    assert len(long_reason) > 3000 and len(long_name) > 200
    entry = {"analysis": long_name, "reason": long_reason}
    keep_run(tmp_path, "run_0001", [TURNOUT], [entry])

    summary, report = synthesize(config)

    # The summary keeps the entry as the agent wrote it.
    assert summary["analyses_left_out"] == {"run_0001": [entry]}
    # The report puts it on one line, so the agent's "## " starts no heading.
    shown = section(report)
    assert one_line(long_name) in shown
    assert one_line(long_reason) in shown
    assert "\u2026" not in shown


def test_a_run_s_reasons_travel_from_the_agent_s_file_to_the_report(tmp_path, config):
    """One test of the whole path, so that no key is pinned by hand in two places.

    The program `true` stands in for OpenCode.  `run_opencode` reads what the
    agent wrote and keeps `run_result.json`.  `synthesize` then reads that file.
    """
    does_nothing = shutil.which("true")
    assert does_nothing, "this test needs the program `true`"
    workspace = tmp_path / "ai_work" / "runs" / "run_0001"
    (workspace / "output").mkdir(parents=True)
    (workspace / "output" / "results.json").write_text(json.dumps(
        {"primary_results": [], "analyses_left_out": [TREATMENT_CONSTANT]},
    ))
    judged = run_opencode(workspace, None, opencode_bin=does_nothing, timeout=10, settle_timeout=0)
    assert judged["validation_status"] == "accepted"

    summary, report = synthesize(config)

    assert summary["analyses_left_out"] == {"run_0001": [TREATMENT_CONSTANT]}
    assert TREATMENT_CONSTANT["reason"] in section(report)


# ---- Runs whose reasons the report does not show ---------------------------------


@pytest.mark.parametrize("status", ["rejected", "running"])
def test_only_an_accepted_run_has_its_reasons_shown(tmp_path, config, status):
    """The report gives no estimate from a run that was not accepted, and no reason.

    A run can be rejected after the tool has kept its list: the model that
    compares the code with the plan may find a contradiction.  A reader should
    not weigh a reason from a run whose analysis the tool refused.  The run that
    is not accepted comes first here, so that a report that numbers the runs by
    their position gives the accepted run the wrong name.
    """
    keep_run(tmp_path, "run_0001", [], [TREATMENT_CONSTANT], status=status)
    keep_run(tmp_path, "run_0002", [TURNOUT], [NO_COLUMN_FOR_EQ13])

    summary, report = synthesize(config)

    assert summary["analyses_left_out"] == {"run_0002": [NO_COLUMN_FOR_EQ13]}
    shown = section(report)
    assert "run_0001" not in shown
    assert shown.index("run_0002") < shown.index(NO_COLUMN_FOR_EQ13["reason"])
    assert TREATMENT_CONSTANT["reason"] not in report
    # The part of the report that follows is still there.
    assert "## Rejection Reasons" in report
    if status == "rejected":
        assert "Plan conformance failed" in report


# ---- When there is nothing but reasons, or nothing to show -----------------------


def test_a_project_whose_every_run_left_everything_out_still_gets_a_report(tmp_path, config):
    """With a constant treatment no agent can estimate anything.

    The report has no estimate to summarize.  It must still be written, because
    the reasons are then the whole finding.
    """
    keep_run(tmp_path, "run_0001", [], [TREATMENT_CONSTANT])
    keep_run(tmp_path, "run_0002", [], [TREATMENT_CONSTANT, NO_COLUMN_FOR_EQ13])

    summary, report = synthesize(config)

    assert summary["estimates_by_outcome"] == {}
    assert summary["analyses_left_out"] == {
        "run_0001": [TREATMENT_CONSTANT],
        "run_0002": [TREATMENT_CONSTANT, NO_COLUMN_FOR_EQ13],
    }
    shown = section(report)
    assert shown.count(TREATMENT_CONSTANT["reason"]) == 2
    assert NO_COLUMN_FOR_EQ13["reason"] in shown


@pytest.mark.parametrize("left_out", [
    pytest.param([], id="an empty list"),
    pytest.param(..., id="a file from before this change, with no such list"),
    pytest.param("H10 has no column", id="a sentence in place of a list"),
    pytest.param(7, id="a number in place of a list"),
    pytest.param(["H10 has no column", 7], id="entries that are not an analysis with a reason"),
    pytest.param([{"analysis": "H10", "reason": "  "}], id="a blank reason"),
    pytest.param([{"analysis": "H10", "reason": None}], id="a reason of null"),
    pytest.param([{"analysis": "H10"}], id="no reason"),
    pytest.param([{"analysis": " ", "reason": "No column."}], id="a reason for no named analysis"),
])
def test_a_run_without_a_usable_list_is_summarized_as_before(tmp_path, config, left_out):
    """The report says so when no run left anything out.

    An empty part would leave the reader unsure whether the tool looked.
    `synthesize` must also still read the runs of a project made before this
    change.  With a faulty list it is lenient, as it is with faulty results: it
    shows no entry that lacks an analysis or a reason, and it does not stop.
    """
    keep_run(tmp_path, "run_0001", [TURNOUT], left_out)

    summary, report = synthesize(config)

    assert summary["analyses_left_out"] == {}
    assert NOTHING_LEFT_OUT in section(report)
    assert summary["accepted_runs"] == 1
    (turnout,) = summary["estimates_by_outcome"].values()
    assert turnout["count"] == 1


def test_a_faulty_entry_does_not_hide_the_good_entry_beside_it(tmp_path, config):
    """One entry has no reason.  The other entry of the same run is still shown."""
    keep_run(tmp_path, "run_0001", [TURNOUT], [{"analysis": "H2", "reason": ""}, NO_BLOCKS])

    summary, report = synthesize(config)

    assert summary["analyses_left_out"] == {"run_0001": [NO_BLOCKS]}
    assert NO_BLOCKS["reason"] in section(report)
