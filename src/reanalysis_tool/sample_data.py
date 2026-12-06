"""Create a small representative sample of raw data for smoke-testing generated code."""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def create_sample_data(
    source_path: Path,
    dest_path: Path,
    n_rows: int = 1000,
    random_state: int = 42,
) -> Path | None:
    """Create a sample dataset from the source file.

    Returns the destination path if successful, or None if the source
    could not be read or the sample is empty.
    """
    try:
        if source_path.suffix.lower() in {".parquet", ".pq"}:
            df = pd.read_parquet(source_path)
        elif source_path.suffix.lower() in {".xlsx", ".xls"}:
            xl = pd.ExcelFile(source_path)
            df = pd.read_excel(source_path, sheet_name=xl.sheets[0])
        else:
            df = pd.read_csv(source_path, low_memory=False)
    except Exception:
        return None

    if len(df) == 0:
        return None

    # Sample up to n_rows; if dataset is smaller, use it whole
    sample_size = min(n_rows, len(df))
    sample = df.sample(n=sample_size, random_state=random_state)

    try:
        if dest_path.suffix.lower() in {".parquet", ".pq"}:
            sample.to_parquet(dest_path, index=False, compression="snappy")
        else:
            sample.to_csv(dest_path, index=False)
    except Exception:
        return None

    return dest_path
