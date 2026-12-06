"""Convert raw data files to Parquet for efficient run-time access."""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pandas as pd

_DELIMITED_EXTENSIONS = {".csv", ".tsv", ".tab", ".txt"}
_EXCEL_EXTENSIONS = {".xlsx", ".xls"}
_PARQUET_EXTENSIONS = {".parquet", ".pq"}


def _read_any(path: Path) -> pd.DataFrame | None:
    ext = path.suffix.lower()
    try:
        if ext in _DELIMITED_EXTENSIONS:
            # Try auto-detect delimiter for common formats
            if ext == ".csv":
                return pd.read_csv(path, low_memory=False)
            # For .tsv/.tab/.txt try tab first, then comma
            try:
                return pd.read_csv(path, sep="\t", low_memory=False)
            except Exception:
                return pd.read_csv(path, low_memory=False)
        elif ext in _EXCEL_EXTENSIONS:
            xl = pd.ExcelFile(path)
            sheet = xl.sheets[0]
            return pd.read_excel(path, sheet_name=sheet)
        elif ext in _PARQUET_EXTENSIONS:
            return pd.read_parquet(path)
    except Exception:
        return None
    return None


def _write_parquet(df: pd.DataFrame, path: Path) -> bool:
    try:
        # Use snappy compression for broad compatibility and good compression
        df.to_parquet(path, index=False, compression="snappy")
        return True
    except Exception:
        return False


def convert_to_parquet(source_path: Path, dest_dir: Path, force: bool = False) -> Path | None:
    """Convert a raw data file to Parquet.

    Returns the Path to the converted Parquet file, or None if conversion failed.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / (source_path.stem + ".parquet")

    if dest_path.exists() and not force:
        return dest_path

    df = _read_any(source_path)
    if df is None:
        return None

    if not _write_parquet(df, dest_path):
        return None

    return dest_path


def convert_raw_dir(raw_dir: Path, cache_dir: Path, force: bool = False) -> dict[str, str]:
    """Convert all supported raw files in raw_dir to Parquet in cache_dir.

    Returns a mapping from original filename -> parquet path (relative string).
    Only includes files that were successfully converted.
    """
    mapping: dict[str, str] = {}
    cache_dir.mkdir(parents=True, exist_ok=True)

    for path in sorted(raw_dir.iterdir()):
        if not path.is_file():
            continue
        ext = path.suffix.lower()
        if ext not in _DELIMITED_EXTENSIONS | _EXCEL_EXTENSIONS | _PARQUET_EXTENSIONS:
            continue

        parquet_path = convert_to_parquet(path, cache_dir, force=force)
        if parquet_path is not None:
            mapping[path.name] = str(parquet_path)

    return mapping
