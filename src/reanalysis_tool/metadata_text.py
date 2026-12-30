"""Text of the files that describe the data, for the model that summarizes the plan.

A researcher may put a data dictionary, a codebook or notes in the folder that
`metadata_dir` names in config.yaml.  The model that summarizes the plan names a
column of the data for each outcome, and a column's name alone may not say what
the column measures.  This module turns the folder into one block of text that
`spec_generator.extract_analysis_spec` adds to its request.
"""
from __future__ import annotations

from pathlib import Path

# The request already has "## Plan Extraction" and "## Data Schema Summary".
HEADING = "## Files that describe the data"

_INTRODUCTION = (
    "The researcher supplied these files. They say what the columns of the data "
    "measure. Each file's text follows the line that gives the file's path."
)
_LEFT_OUT = (
    "These files from the researcher are not text files, so they were left out "
    "and you have not seen what they say:"
)


def describe_data_files(folder: Path) -> str:
    """Return the text of every file in *folder*, or "" if there is none.

    Hidden files and files in hidden folders are skipped, because programs such
    as the Finder and git write them and they describe no data.  The files come
    in the sorted order of their paths, so that the same folder gives the same
    request each time.  A file is named by its path inside the folder: the full
    path would send the name of the researcher's home folder to the model service.

    No file is shortened.  A file that is not text is named and left out, so that
    the model does not take the files it was sent for all of them.
    """
    if not folder.is_dir():
        return ""

    blocks: list[str] = []
    left_out: list[str] = []
    for path in sorted(folder.rglob("*")):
        relative = path.relative_to(folder)
        if any(part.startswith(".") for part in relative.parts) or not path.is_file():
            continue
        name = relative.as_posix()
        text = _read_text(path)
        if text is None:
            left_out.append(f"- {name} was left out.")
        else:
            blocks.append(f'<file path="{name}">\n{text.rstrip("\n")}\n</file>')

    if not blocks and not left_out:
        return ""
    parts = [HEADING]
    if blocks:
        parts += [_INTRODUCTION, *blocks]
    if left_out:
        parts += [_LEFT_OUT, "\n".join(left_out)]
    return "\n\n".join(parts) + "\n"


def _read_text(path: Path) -> str | None:
    """Return the text of *path*, or None if the file is not text or cannot be read.

    A byte of value zero marks a PDF, a workbook or another file that is not
    text.  Text is tried first as UTF-8, with or without the mark of three bytes
    that Excel writes at the start of a file, and then as Windows-1252, which is
    how Excel on Windows saves a csv file with accented letters.
    """
    try:
        raw = path.read_bytes()
    except OSError:
        return None
    if b"\x00" in raw:
        return None
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return None
