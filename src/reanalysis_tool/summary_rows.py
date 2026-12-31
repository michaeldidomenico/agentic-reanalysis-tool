"""Which rows of a data file the summary for the language model is computed from.

Data files are often sorted, by village, by block or by treatment arm.  The
first 1000 rows of a sorted file can show a treatment that is always 0 although
it varies further down.  So the summary is computed from the first rows of the
file, which a person who opens the file also sees, plus a simple random sample
of the other rows.
"""
from __future__ import annotations

import numpy as np

# The seed of the random sample of every file.  It is the only input to the
# random draw besides the number of rows.  The file's name, folder and date and
# the other files of the folder play no part, so the same file gives the same
# summary on any machine and in any run.
SAMPLE_SEED = 20261231


def rows_for_summary(total_rows: int, first_rows: int, max_rows: int) -> np.ndarray:
    """Positions, in file order, of the rows that the summary is computed from.

    The rows are the first ``first_rows`` rows plus a simple random sample,
    without replacement, of ``max_rows`` of the other rows.  A file with at most
    ``first_rows + max_rows`` rows is used whole.  Positions count from 0.
    """
    if total_rows <= first_rows + max_rows:
        return np.arange(total_rows)
    # A new generator for every file: a generator shared by the files of a
    # folder would make the rows of one file depend on the files read before it.
    # SAMPLE_SEED is looked up here, at each call, so that a changed seed is used.
    rng = np.random.default_rng(SAMPLE_SEED)
    later_rows = np.arange(first_rows, total_rows)
    drawn = rng.choice(later_rows, size=max_rows, replace=False)
    # Sorting puts the rows back in file order, so that the values listed in the
    # summary come in the order in which a person reading the file meets them.
    return np.concatenate([np.arange(first_rows), np.sort(drawn)])
