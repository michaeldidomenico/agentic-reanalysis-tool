"""What the tests of the two whole-file numbers share: unused rows, rule 8, the request sent.

For each column the summary of a data file gives `nunique_file`, the number of
distinct values that are not missing, and `missing_rows_file`, the number of
rows in which the column is missing.  The tool computes both from every row.
The other numbers of a column come from the first 10 rows and a random 1000 of
the others.  Four test files use the helpers below: two about how the tool
counts, and two about what the model is sent.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from hypotheses_support import H1, new_project, reply_with, stand_in_model_service, start_one_run
from rows_sampled_support import N_DRAWN, N_FIRST

from reanalysis_tool.spec_generator import format_schema_summary
from reanalysis_tool.summary_rows import rows_for_summary

# Rule 8 as Jake Bowers approved it on 2026-12-31.
RULE_8 = (
    "8. For each column, the schema summary gives two numbers that are computed from every "
    'row of the file. "nunique_file" is the number of distinct values in the column, not '
    'counting missing values. "missing_rows_file" is the number of rows in which the column '
    "has no value. The other numbers of a column, and its sample values, are computed only "
    'from the rows counted in "rows_used": the first 10 rows of the file and a random sample '
    "of the other rows. A value that is rare in the file may be absent from the sample "
    'values. So use "nunique_file" and "missing_rows_file", not the sample values, when you '
    "decide how many values a column takes, for example whether it is binary. Use them also "
    "when you decide whether a column has the same value in every row, as rule 7 asks. A "
    'column has the same value in every row when "nunique_file" is 1 and '
    '"missing_rows_file" is 0. When "nunique_file" is 1 and "missing_rows_file" is above 0, '
    "the rows with no value may be the second value of the column, for example a treatment "
    "recorded as 1 or left blank. Do not leave an analysis out because of such a column. "
    'Describe the column in the field named "decision_notes".'
)

# The text between the title of the summary and the summary, in the user message.
HEADING_AFTER_TITLE = (
    '("nunique_file" and "missing_rows_file" from every row; the other numbers from '
    '"rows_used" of the "total_rows" rows of each file)'
)

# The two earlier versions of rule 8, without the "8. ".  The first told the
# model that it could not know whether a column is constant.  The second named
# a percent of missing rows, which shows 2 missing rows of 50,000 as 0.0, and
# called a column of 1s and blanks constant.
FIRST_RULE_8 = (
    'The schema summary of each file is computed from the rows counted in "rows_used", out '
    'of the "total_rows" rows of the file: the first 10 rows and a random sample of the '
    'others. When "rows_used" is smaller than "total_rows", a value that is rare in the file '
    "may be absent from the summary, and a column may look constant or mostly missing when it "
    "is not. So for such a file do not leave an analysis out only because a column looks "
    "constant or mostly missing in the summary. In that case describe the column in the field "
    'named "decision_notes". The analyst will then know to check the whole file. When '
    '"rows_used" equals "total_rows", the summary shows every row of the file, and a constant '
    "column is a reason to leave the analysis out, as rule 7 says."
)
SECOND_RULE_8 = (
    "For each column the schema summary gives two numbers computed from every row of the "
    'file: "nunique_file", the number of distinct values, and "missing_pct_file", the percent '
    'of rows that have no value. The sample values and "nunique_sample" come only from the '
    'rows counted in "rows_used": the first 10 rows and a random sample of the others. Decide '
    'whether a column is constant or mostly missing from "nunique_file" and '
    '"missing_pct_file", not from the sample values. A column whose "nunique_file" is 1 is '
    "constant in the whole file, which is a reason to leave the analysis out, as rule 7 says."
)
# Every sentence of the two: 6 of the first and 4 of the second.  In these two
# texts a full stop and a space end a sentence and nothing else.
EARLIER_SENTENCES = tuple(
    sentence if sentence.endswith(".") else sentence + "."
    for rule in (FIRST_RULE_8, SECOND_RULE_8)
    for sentence in rule.split(". ")
)
# Parts of those sentences.  A version that keeps half a sentence, or rewords
# its beginning, is found by these and not by the whole sentences.
EARLIER_PARTS = (
    'The schema summary of each file is computed from the rows counted in "rows_used"',
    "a value that is rare in the file may be absent from the summary",
    "a column may look constant or mostly missing when it is not",
    "do not leave an analysis out only because a column looks constant",
    'When "rows_used" equals "total_rows"',
    "the summary shows every row of the file",
    "check the whole file",
    "missing_pct_file",
    "is constant in the whole file",
    "which is a reason to leave the analysis out",
)
N_ROWS_IN_PROJECT = 1500


def rows_not_used(n_rows: int) -> np.ndarray:
    """Rows after the first 1010 that the summary of a file of `n_rows` rows leaves out.

    A wrong version may count in the rows used, or in the first 1010 rows.  A
    value in one of these rows is in neither set, so both versions miss it.
    The tool's own function says which rows it uses.
    """
    used = rows_for_summary(n_rows, N_FIRST, N_DRAWN)
    return np.setdiff1d(np.arange(N_FIRST + N_DRAWN, n_rows), used)


def whole_file_numbers(file_summary: dict, name: str) -> tuple:
    """(`nunique_file`, `missing_rows_file`) of a column, each of which must be an int.

    A count as a decimal number, as a numpy number or as text would be written
    differently in the request to the model, or not at all.
    """
    described = next(c for c in file_summary["columns"] if c["name"] == name)
    numbers = (described["nunique_file"], described["missing_rows_file"])
    assert [type(number) for number in numbers] == [int, int], name
    return numbers


def request_sent(tmp_path, monkeypatch) -> dict:
    """The system and the user message that the tool really sends, each on one line.

    The project's data file has 1500 rows, so that 1010 of them are used.  Its
    columns are the ones that the made-up reply names, and `district`.  That
    column is 0 in every row used.  Among the rows after row 1010 that are not
    used, it is 7 in one and missing in 30 others.
    """
    project = new_project(tmp_path, monkeypatch)
    row = np.arange(N_ROWS_IN_PROJECT)
    not_used = rows_not_used(N_ROWS_IN_PROJECT)
    district = np.zeros(N_ROWS_IN_PROJECT)
    district[not_used[0]] = 7
    district[not_used[1:31]] = np.nan
    data = pd.DataFrame({"m1": row % 2, "m3": row % 3, "treat": (row >= 750).astype(int),
                         "district": district})
    data.to_csv(project / "input" / "raw_data" / "data.csv", index=False)
    model_service = stand_in_model_service(monkeypatch)
    model_service.reply = reply_with([H1])
    start_one_run(project)
    messages = model_service.requests[0]["messages"]
    assert sorted(m["role"] for m in messages) == ["system", "user"]
    return {m["role"]: " ".join(m["content"].split()) for m in messages}


def made_up_column(name: str, k: int) -> dict:
    """A column of a summary whose four numbers all differ and depend on `k`.

    No file gives these numbers, so a version of `format_schema_summary` that
    works one of them out from the others sends a different number.
    """
    return {"name": name, "dtype": "int64", "missing_pct": 1.5 + k, "nunique_sample": 3 + k,
            "missing_rows_file": 49_998 + k, "nunique_file": 1_448_832 + k,
            "sample_values": [0, 1, 2]}


def made_up_file(filename: str, columns: list[dict]) -> dict:
    """A file of a summary.  No rule gives 123 rows used out of 2,000,000."""
    return {"filename": filename, "format": "csv", "total_rows": 2_000_000, "rows_used": 123,
            "columns": columns}


def sent_files(files: list[dict]) -> list[dict]:
    """What `format_schema_summary` writes about each file, read back from its text."""
    return json.loads(format_schema_summary({"n_files": len(files), "files": files}))["files"]
