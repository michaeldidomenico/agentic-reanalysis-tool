"""Inspect raw data files and produce a deterministic data inventory."""
from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel

from reanalysis_tool.config import Config
from reanalysis_tool.summary_rows import rows_for_summary
from reanalysis_tool.whole_file_counts import counts_from_every_row

_ALLOWED_EXTENSIONS = {".csv", ".xlsx", ".xls", ".parquet", ".delta", ".tsv", ".tab", ".txt"}


class ColumnMetadata(BaseModel):
    name: str
    type: str
    missing_rate: float
    unique_values: int
    role_candidates: list[str] = []


class ColumnMetadataV2(ColumnMetadata):
    """Extended column metadata with profiling helpers.

    Backward compatible superset of :class:`ColumnMetadata`.
    """

    sample_values: list[Any] = []
    date_range: dict[str, Any] | None = None
    is_pk_candidate: bool = False
    n_rows: int = 0


class FileInventory(BaseModel):
    path: str
    format: str
    n_rows: int
    n_columns: int
    columns: list[dict[str, Any]]
    sheets: list[str] = []
    duplicate_records: int = 0
    warnings: list[str] = []


class DataInventory(BaseModel):
    schema_version: str = "1.0"
    inventory_id: str
    source_dirs: dict[str, str]
    files: list[dict[str, Any]]
    derived_insights: dict[str, list[str]] = {}


def _detect_role(name: str) -> list[str]:
    lower = name.lower()
    candidates = []
    if any(k in lower for k in ["id", "identifier", "subject", "apartment"]):
        candidates.append("id")
    if any(k in lower for k in ["treat", "arm", "assignment", "group", "random"]):
        candidates.append("treatment")
    if any(k in lower for k in ["outcome", "result", "score", "kwh", "y_", "endline"]):
        candidates.append("outcome")
    if any(k in lower for k in ["covariate", "baseline", "x_", "predictor"]):
        candidates.append("covariate")
    if any(k in lower for k in ["weight", "wt"]):
        candidates.append("weight")
    if any(k in lower for k in ["cluster", "site", "school", "site", "block"]):
        candidates.append("cluster")
    if any(k in lower for k in ["time", "date", "year", "month", "period", "week"]):
        candidates.append("time")
    if not candidates:
        candidates.append("covariate")
    return candidates


def _infer_type(series: pd.Series) -> str:
    """Infer a coarse column type.

    Distinguishes genuine integers from floats (including float columns that
    only ever hold whole values) and recognises date-like object columns.
    """
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_integer_dtype(series):
        return "integer"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "date"
    if pd.api.types.is_float_dtype(series):
        non_null = series.dropna()
        # Copy of float data that is always whole-valued behaves like an integer.
        if not non_null.empty:
            try:
                if bool((non_null % 1 == 0).all()):
                    return "integer"
            except TypeError:
                pass
        return "float"
    # Object / string columns: probe for numeric or date content.
    non_null = series.dropna()
    if not non_null.empty:
        try:
            converted = pd.to_numeric(non_null, errors="raise")
        except (ValueError, TypeError):
            pass
        else:
            try:
                if bool((converted % 1 == 0).all()):
                    return "integer"
            except TypeError:
                pass
            return "float"
        try:
            with warnings.catch_warnings():
                # Parsing heterogeneous date strings is only a probe here.
                warnings.simplefilter("ignore")
                pd.to_datetime(non_null, errors="raise")
        except (ValueError, TypeError):
            pass
        else:
            return "date"
    return "string"


def _native(value: Any) -> Any:
    """Convert numpy/pandas scalars to plain Python values for JSON safety."""
    if value is None:
        return None
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return item()
        except (ValueError, AttributeError):
            return value
    return value


def _extract_sample_values(series: pd.Series, col_type: str, limit: int = 5) -> list[Any]:
    """Return a compact sample of a column's values.

    Categorical columns return up to ``limit`` most frequent values (descending
    frequency). Numeric columns return ``[min, max, ...distinct samples]``.
    """
    non_null = series.dropna()
    if non_null.empty:
        return []

    if col_type in {"integer", "float"}:
        try:
            minimum = _native(non_null.min())
            maximum = _native(non_null.max())
        except TypeError:
            return []
        samples = [minimum, maximum]
        for value in pd.unique(non_null):
            native = _native(value)
            if native not in samples:
                samples.append(native)
            if len(samples) >= limit:
                break
        return samples[:limit]

    try:
        counts = non_null.value_counts()
    except TypeError:  # pragma: no cover - unhashable values
        return []
    return [_native(value) for value in counts.index[:limit]]


def _extract_date_range(series: pd.Series, col_type: str) -> dict[str, Any] | None:
    """Return ``{"min": ..., "max": ...}`` ISO strings for date columns."""
    if col_type != "date":
        return None
    non_null = series.dropna()
    if non_null.empty:
        return None
    try:
        parsed = pd.to_datetime(non_null, errors="coerce").dropna()
    except (ValueError, TypeError):
        return None
    if parsed.empty:
        return None
    return {"min": parsed.min().isoformat(), "max": parsed.max().isoformat()}


def _read_file(path: Path) -> tuple[pd.DataFrame, str, list[str]]:
    ext = path.suffix.lower()
    if ext == ".csv":
        df = pd.read_csv(path, low_memory=False)
        return df, "csv", []
    elif ext in {".tsv", ".tab", ".txt"}:
        # Try tab-delimited first, fall back to comma
        try:
            df = pd.read_csv(path, sep="\t", low_memory=False)
        except Exception:
            df = pd.read_csv(path, low_memory=False)
        return df, ext.lstrip("."), []
    elif ext in {".xlsx", ".xls"}:
        xl = pd.ExcelFile(path)
        sheet = xl.sheets[0]
        df = pd.read_excel(path, sheet_name=sheet)
        return df, "xlsx", xl.sheets
    elif ext == ".parquet":
        df = pd.read_parquet(path)
        return df, "parquet", []
    else:
        raise ValueError(f"Unsupported file format: {ext}")


def _build_column_metadata(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Build the per-column metadata dicts (with V2 profiling fields)."""
    n_rows = len(df)
    cols: list[dict[str, Any]] = []
    for col in df.columns:
        series = df[col]
        missing_rate = float(series.isna().mean())
        unique_values = int(series.nunique())
        col_type = _infer_type(series)
        roles = _detect_role(str(col))
        metadata = ColumnMetadataV2(
            name=str(col),
            type=col_type,
            missing_rate=round(missing_rate, 4),
            unique_values=unique_values,
            role_candidates=roles,
            sample_values=_extract_sample_values(series, col_type),
            date_range=_extract_date_range(series, col_type),
            is_pk_candidate=bool(n_rows > 0 and missing_rate == 0.0 and unique_values == n_rows),
            n_rows=n_rows,
        )
        cols.append(metadata.model_dump())
    return cols


def inspect_data(config: Config, output_path: Path | None = None) -> DataInventory:
    raw_dir = Path(config.input.raw_data_dir)
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw data directory not found: {raw_dir}")

    files: list[FileInventory] = []
    derived: dict[str, list[str]] = {
        "candidate_id_variables": [],
        "candidate_treatment_variables": [],
        "candidate_outcome_variables": [],
        "candidate_cluster_variables": [],
        "date_like_variables": [],
    }

    for path in sorted(raw_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in _ALLOWED_EXTENSIONS:
            continue

        try:
            df, fmt, sheets = _read_file(path)
        except Exception as exc:  # noqa: BLE001 allowed for file read errors
            files.append(
                FileInventory(
                    path=str(path),
                    format=path.suffix.lower().lstrip("."),
                    n_rows=0,
                    n_columns=0,
                    columns=[],
                    warnings=[f"Failed to read file: {exc}"],
                )
            )
            continue

        duplicates = int(df.duplicated().sum())
        cols = _build_column_metadata(df)

        # Refresh role-derived insights from the built column metadata. In
        # addition to the name heuristics, promote PK candidates as id vars.
        for col_meta in cols:
            col_name = col_meta["name"]
            roles = col_meta.get("role_candidates", [])
            if "id" in roles or col_meta.get("is_pk_candidate", False):
                derived["candidate_id_variables"].append(col_name)
            if "treatment" in roles:
                derived["candidate_treatment_variables"].append(col_name)
            if "outcome" in roles:
                derived["candidate_outcome_variables"].append(col_name)
            if "cluster" in roles:
                derived["candidate_cluster_variables"].append(col_name)
            if "time" in roles:
                derived["date_like_variables"].append(col_name)

        files.append(
            FileInventory(
                path=str(path.relative_to(raw_dir)),
                format=fmt,
                n_rows=len(df),
                n_columns=len(df.columns),
                columns=cols,
                sheets=sheets,
                duplicate_records=duplicates,
                warnings=[],
            )
        )

    inventory = DataInventory(
        schema_version="1.0",
        inventory_id=raw_dir.name,
        source_dirs={"raw_data": str(raw_dir), "metadata": config.input.metadata_dir},
        files=[f.model_dump() for f in files],
        derived_insights=derived,
    )
    return inventory

def _read_whole(p: Path) -> pd.DataFrame:
    """Read every row of a data file; for an Excel file, every row of its first sheet."""
    if p.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(p)
    return _read_file(p)[0]


def compact_schema_summary(
    raw_data_dir: str | Path,
    *,
    max_rows: int = 1000,
    first_rows: int = 10,
) -> dict[str, Any]:
    """Describe each data file to the language model.

    Most of the description of a file is computed from its first ``first_rows``
    rows plus a simple random sample, without replacement, of ``max_rows`` of
    the other rows (see :mod:`reanalysis_tool.summary_rows`).  A file with at
    most ``first_rows + max_rows`` rows is used whole.  The first rows of a
    sorted file alone can show a column as constant that varies further down.

    A random sample can do the same to a column with a rare value.  So two
    numbers of each column, ``nunique_file`` and ``missing_rows_file``, are
    computed from every row of the file, whatever ``first_rows`` and
    ``max_rows`` are (see :mod:`reanalysis_tool.whole_file_counts`).

    Each file is read whole, once, because rows cannot be drawn at random from a
    file whose number of rows is unknown.  Reading takes time and memory in
    proportion to the size of the file, so a file of millions of rows may take
    minutes and must fit in memory.  The output stays small (about 200 to 500
    tokens for a file) whatever the size of the file.

    The same file gives the same description in every run and on every machine,
    because the sample depends only on the number of rows and on
    ``summary_rows.SAMPLE_SEED``.

    Returns a plain dict::

        {
          "n_files": 1,
          "files": [
            {
              "filename": "nycha_energy.csv",
              "format": "csv",
              "total_rows": 1448832,
              "rows_used": 1010,
              "columns": [
                {"name": "kwh_total", "dtype": "float64",
                 "missing_pct": 2.1, "nunique_sample": 872,
                 "nunique_file": 301654, "missing_rows_file": 30112,
                 "sample_values": [0.0, 98.7, 1.23, 4.56, 7.89]},
                ...
              ]
            }
          ]
        }

    ``total_rows`` is the exact number of data rows of the file, and
    ``rows_used`` is the number of rows that the description is computed from.
    ``missing_pct``, ``nunique_sample`` and ``sample_values`` describe the rows
    used, not the whole file.  ``nunique_file`` is the number of distinct values
    of the column in all ``total_rows`` rows, not counting missing values, and
    ``missing_rows_file`` is the number of those rows in which the column is
    missing.  A file that cannot be read is left out.

    For columns with at most 20 distinct values, ``sample_values`` contains
    ``{"value": ..., "count": ...}`` dicts sorted by frequency; otherwise it
    holds the smallest value, the largest, and up to 3 more distinct values.
    """
    if first_rows < 0 or max_rows < 0:
        # Checked here and not below, where a failed read makes the tool skip
        # the file: a wrong argument must not look like a folder with no data.
        raise ValueError("first_rows and max_rows must be 0 or more.")
    raw = Path(raw_data_dir)
    if not raw.exists():
        return {"n_files": 0, "files": []}

    out: list[dict[str, Any]] = []
    for p in sorted(raw.iterdir()):
        if not p.is_file() or p.suffix.lower() not in _ALLOWED_EXTENSIONS:
            continue
        try:
            whole = _read_whole(p)
        except Exception:  # noqa: BLE001,S112
            continue
        total = len(whole)
        df = whole.iloc[rows_for_summary(total, first_rows, max_rows)]

        cols_out: list[dict[str, Any]] = []
        for col_name in df.columns:
            series = df[col_name]
            non_null = series.dropna()
            missing_pct = round(float(series.isna().mean()) * 100, 1)
            nunique = int(series.nunique())
            # From `whole`, every row of the file, and not from `df`, the rows used.
            nunique_file, missing_rows_file = counts_from_every_row(whole[col_name])
            dtype_str = str(series.dtype)
            if non_null.empty:
                samples: list[Any] = []
            elif nunique <= 20:
                top = non_null.value_counts().head(5)
                samples = [
                    {"value": _native(v), "count": int(c)}
                    for v, c in top.items()
                ]
            else:
                minimum = _native(non_null.min())
                maximum = _native(non_null.max())
                samples = [minimum, maximum]
                for v in pd.unique(non_null):
                    nv = _native(v)
                    if nv not in samples and len(samples) < 5:
                        samples.append(nv)

            # Probe object columns for numeric/date content
            if dtype_str == "object":
                probe_type = _infer_type(series)
                if probe_type != "string":
                    dtype_str = probe_type

            cols_out.append({
                "name": str(col_name),
                "dtype": dtype_str,
                "missing_pct": missing_pct,
                "nunique_sample": nunique,
                "nunique_file": nunique_file,
                "missing_rows_file": missing_rows_file,
                "sample_values": samples,
            })

        out.append({
            "filename": p.name,
            "format": p.suffix.lower().lstrip("."),
            "total_rows": total,
            "rows_used": len(df),
            "columns": cols_out,
        })

    return {"n_files": len(out), "files": out}
