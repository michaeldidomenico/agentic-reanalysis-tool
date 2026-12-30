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
from reanalysis_tool.synthesizer import _build_report, synthesize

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
    "decision_notes": [],
}
NO_COLUMN_FOR_EQ13 = {
    "analysis": "H10: effect of the information on the answer to question Eq13",
    "reason": "No column of the data holds the answers to Eq13.",
}
NO_BLOCKS = {
    "analysis": "H3: effect of the information on turnout, within blocks",
    "reason": "The plan assigns treatment within blocks, and no column records the blocks.",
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
    """Three agents finished.  One left out two analyses, one left out one, one none.

    The reader must learn which run gave which reason.  The run that left
    nothing out is not listed.
    """
    keep_run(tmp_path, "run_0001", [TURNOUT], [NO_COLUMN_FOR_EQ13, NO_BLOCKS])
    keep_run(tmp_path, "run_0002", [TURNOUT], [])
    keep_run(tmp_path, "run_0003", [TURNOUT], [NO_COLUMN_FOR_EQ13])

    summary, report = synthesize(config)

    assert summary["analyses_left_out"] == {
        "run_0001": [NO_COLUMN_FOR_EQ13, NO_BLOCKS],
        "run_0003": [NO_COLUMN_FOR_EQ13],
    }
    shown = section(report)
    assert NOTHING_LEFT_OUT not in shown
    assert "run_0002" not in shown
    # Each run is named once, before its own entries and after the earlier run's.
    assert shown.count("run_0001") == 1
    assert shown.count("run_0003") == 1
    first, third = shown.index("run_0001"), shown.index("run_0003")
    assert first < shown.index(NO_BLOCKS["reason"]) < third
    assert first < shown.index(NO_BLOCKS["analysis"]) < third
    # Run 1 and run 3 both left out H10, so its analysis and reason appear twice.
    assert shown.count(NO_COLUMN_FOR_EQ13["analysis"]) == 2
    assert shown.count(NO_COLUMN_FOR_EQ13["reason"]) == 2
    assert shown.index(NO_COLUMN_FOR_EQ13["reason"]) < third < shown.rindex(NO_COLUMN_FOR_EQ13["reason"])
    # The estimates are still summarized as before.
    assert summary["accepted_runs"] == 3
    assert len(summary["estimates_by_outcome"]) == 1


def test_two_wordings_of_one_analysis_are_both_shown(tmp_path, config):
    """Agents name an analysis in their own words, and nothing can match the names.

    So the report lists each run's entries and merges none of them.
    """
    other_wording = {
        "analysis": "Hypothesis 10 (Eq13)",
        "reason": "I searched all 212 column names for Eq13 and found none.",
    }
    keep_run(tmp_path, "run_0001", [TURNOUT], [NO_COLUMN_FOR_EQ13])
    keep_run(tmp_path, "run_0002", [TURNOUT], [other_wording])

    summary, report = synthesize(config)

    assert summary["analyses_left_out"] == {
        "run_0001": [NO_COLUMN_FOR_EQ13], "run_0002": [other_wording],
    }
    shown = section(report)
    for entry in (NO_COLUMN_FOR_EQ13, other_wording):
        assert entry["analysis"] in shown
        assert entry["reason"] in shown


def test_a_long_reason_is_shown_whole(tmp_path, config):
    """The reason holds the numbers that support it, so the report cuts nothing.

    Other parts of the report cut a note at 240 characters.  This reason is
    longer.  It also has a line break and the character `|`, which would end a
    list item or split a table cell.  The report keeps every word, on one line.
    """
    numbers = "; ".join(f"block {block}: {block * 3} of {block * 7} rows missing" for block in range(1, 21))
    long_reason = (
        "Too much of the outcome m9 is missing.\nBy block | missing: " + numbers
        + ". The plan does not say how to treat missing outcomes."
    )
    assert len(long_reason) > 600
    entry = {"analysis": "H7: effect on m9", "reason": long_reason}
    keep_run(tmp_path, "run_0001", [TURNOUT], [entry])

    summary, report = synthesize(config)

    # The summary keeps the reason as the agent wrote it.
    assert summary["analyses_left_out"]["run_0001"][0]["reason"] == long_reason
    shown = section(report)
    assert one_line(long_reason) in shown
    assert "\u2026" not in shown
    # The whole entry is in one list item, so no line of it starts a new block.
    reason_line = next(line for line in shown.splitlines() if "block 20:" in line)
    assert "Too much of the outcome m9 is missing." in reason_line
    assert "The plan does not say how to treat missing outcomes." in reason_line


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


@pytest.mark.parametrize("status", ["rejected", "failed_execution"])
def test_the_reasons_of_a_rejected_run_are_not_shown(tmp_path, config, status):
    """The report gives no estimate from a rejected run, and no reason either.

    A run can be rejected after the tool has kept its list: the model that
    compares the code with the plan may find a contradiction.  A reader should
    not weigh a reason from a run whose analysis the tool refused.
    """
    keep_run(tmp_path, "run_0001", [TURNOUT], [NO_COLUMN_FOR_EQ13])
    keep_run(tmp_path, "run_0002", [], [TREATMENT_CONSTANT], status=status)

    summary, report = synthesize(config)

    assert summary["analyses_left_out"] == {"run_0001": [NO_COLUMN_FOR_EQ13]}
    assert TREATMENT_CONSTANT["reason"] not in report
    assert "run_0002" not in section(report)
    assert summary["rejected_runs"] == 1


# ---- When there is nothing to show, or nothing but reasons -----------------------


def test_the_report_says_so_when_no_run_left_anything_out(tmp_path, config):
    """An empty section would leave the reader unsure whether the tool looked."""
    keep_run(tmp_path, "run_0001", [TURNOUT], [])
    keep_run(tmp_path, "run_0002", [TURNOUT], [])

    summary, report = synthesize(config)

    assert summary["analyses_left_out"] == {}
    assert section(report).strip() == NOTHING_LEFT_OUT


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


# ---- Files from before this change, and faulty lists ---------------------------


@pytest.mark.parametrize("left_out", [
    pytest.param(..., id="a file with no such list"),
    pytest.param(None, id="null"),
    pytest.param("H10 has no column", id="a sentence in place of a list"),
    pytest.param(["H10 has no column", 7], id="entries that are not an analysis with a reason"),
    pytest.param([{"analysis": "H10", "reason": "  "}], id="a blank reason"),
    pytest.param(NO_COLUMN_FOR_EQ13, id="one entry in place of a list"),
])
def test_a_run_without_a_usable_list_is_summarized_as_before(tmp_path, config, left_out):
    """`synthesize` must still read the runs of a project made before this change.

    It is also lenient with a faulty file, as it is with faulty results: it
    shows no entry that lacks an analysis or a reason, and it does not stop.
    """
    keep_run(tmp_path, "run_0001", [TURNOUT], left_out)

    summary, report = synthesize(config)

    assert summary["analyses_left_out"] == {}
    assert section(report).strip() == NOTHING_LEFT_OUT
    assert summary["accepted_runs"] == 1
    assert len(summary["estimates_by_outcome"]) == 1


def test_a_faulty_entry_does_not_hide_the_good_entry_beside_it(tmp_path, config):
    """One entry has no reason.  The other entry of the same run is still shown."""
    keep_run(tmp_path, "run_0001", [TURNOUT], [{"analysis": "H2", "reason": ""}, NO_BLOCKS])

    summary, report = synthesize(config)

    assert summary["analyses_left_out"] == {"run_0001": [NO_BLOCKS]}
    assert NO_BLOCKS["reason"] in section(report)


def test_a_bare_array_of_results_is_read_as_before(tmp_path, config):
    """An agent's own results.json may be a bare array, which has no such list."""
    output = tmp_path / "ai_work" / "runs" / "run_0001" / "output"
    output.mkdir(parents=True)
    (output / "results.json").write_text(json.dumps([TURNOUT]), encoding="utf-8")

    summary, report = synthesize(config)

    assert summary["analyses_left_out"] == {}
    assert section(report).strip() == NOTHING_LEFT_OUT


def test_the_report_is_built_from_a_summary_made_before_this_change(config):
    """Other code and tests build a report from a summary that they wrote themselves.

    Such a summary has no entry for the analyses left out.  The report is still
    built.
    """
    older = {
        "total_runs": 1, "accepted_runs": 1, "rejected_runs": 0, "acceptance_rate": 1.0,
        "total_llm_usage": {"estimated_cost": 0.0, "total_tokens": 0},
        "estimates_by_outcome": {}, "run_decisions": {}, "rejection_reasons": [],
    }
    report = _build_report(older, config, [])
    assert section(report).strip() == NOTHING_LEFT_OUT
