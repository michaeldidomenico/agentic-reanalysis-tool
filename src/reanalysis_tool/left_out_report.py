"""Show, in the final report, why an agent left an analysis out.

An agent may leave out an analysis that the data do not allow.  The tool keeps
the analysis and the agent's reason in the run's ``run_result.json``.  The
functions here collect those entries from the accepted runs and write the part
of the report that shows them.
"""
from __future__ import annotations

from typing import Any

from reanalysis_tool.result_validator import validate_analyses_left_out

HEADING = "## Analyses Left Out"
NOTHING_LEFT_OUT = "No accepted run left an analysis out."


def analyses_left_out_by_run(accepted: list[dict[str, Any]]) -> dict[str, list[dict[str, str]]]:
    """The analyses that each accepted run left out, with the run's reasons.

    *accepted* holds the loaded results of the accepted runs.  The result maps
    the name of a run's folder to that run's entries, exactly as the agent wrote
    them.  A run with no usable entry is absent.  A faulty entry is dropped and
    the others are kept, because the report step must also read the files of
    older or damaged runs without stopping.
    """
    by_run: dict[str, list[dict[str, str]]] = {}
    for run in accepted:
        entries, _dropped = validate_analyses_left_out(run.get("analyses_left_out"))
        if entries:
            by_run[run.get("_run_dir", "unknown")] = entries
    return by_run


def _one_line(text: str) -> str:
    # An agent's text may hold line breaks.  On one line it cannot start a
    # heading or end the list item that holds it.
    return " ".join(str(text).split())


def left_out_lines(by_run: dict[str, list[dict[str, str]]]) -> list[str]:
    """The lines of the report's part on the analyses left out.

    Each run is named once, with its entries under the name.  Nothing is cut:
    the reason holds the numbers that support it.
    """
    lines = [HEADING, ""]
    if not by_run:
        return [*lines, NOTHING_LEFT_OUT, ""]
    lines += [
        "Each analysis below was left out by the run named above it, for the reason",
        "that the run gave. The tool did not check the reasons against the data.",
        "",
    ]
    for run, entries in sorted(by_run.items()):
        lines += [f"### `{run}`", ""]
        for entry in entries:
            lines.append(f"- {_one_line(entry['analysis'])}")
            lines.append(f"  - Reason: {_one_line(entry['reason'])}")
        lines.append("")
    return lines
