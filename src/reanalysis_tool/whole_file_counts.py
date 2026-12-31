"""Two numbers about a column that are computed from every row of its data file.

The summary for the language model describes a column from the first rows of
the file and a random sample of the others (see :mod:`summary_rows`).  A
treatment that 5 of 50,000 units received is usually 0 in every row of such a
sample, and the model would take the column for a constant.  The tool has read
every row by then, so it also counts, in all of them, the distinct values of
the column and the rows in which the column is missing.
"""
from __future__ import annotations

import pandas as pd


def counts_from_every_row(column: pd.Series) -> tuple[int, int]:
    """Number of distinct values of ``column`` and number of rows where it is missing.

    ``column`` is a column of the whole file as pandas read it.  A missing
    value is not counted as a value.  Missing is what pandas calls missing:
    blank text in a parquet file is a value, and a blank cell of a csv file is
    missing because pandas reads it so.  The values are counted as they are.
    Rounding numbers or trimming text would merge values that the analyst will
    meet as different, and the model would be told of fewer values than the
    column takes.

    The second number is a number of rows and not a percent.  A percent rounded
    to one decimal place shows 2 missing rows of 50,000 as 0.0, the same as
    none, and the model must tell a column that is never missing from one that
    is missing in a few rows.

    Both numbers are plain ``int``, so that they are written as whole numbers
    in the JSON text that the model reads.
    """
    return int(column.nunique(dropna=True)), int(column.isna().sum())
