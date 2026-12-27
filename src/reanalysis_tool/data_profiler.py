"""Deterministic data profiling for code generation context."""
from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import pandas as pd

from reanalysis_tool.config import Config

# Categorical sampling thresholds.
_MAX_CATEGORICAL_UNIQUE = 20
_TOP_N_VALUES = 5
# Maximum rendered length for a single cell value in a markdown table.
_MAX_VALUE_LEN = 40


def _format_value(value: Any) -> str:
    """Render a single cell value for a markdown table cell."""
    text = str(value).replace("|", "\\|").replace("\n", " ").strip()
    if len(text) > _MAX_VALUE_LEN:
        text = text[: _MAX_VALUE_LEN - 3] + "..."
    return text


def _format_date(value: Any) -> str:
    """Render a date-like value, dropping a midnight time component."""
    try:
        ts = pd.Timestamp(value)
    except Exception:  # noqa: BLE001
        return _format_value(value)
    if pd.isna(ts):
        return _format_value(value)
    if ts == ts.normalize():
        return ts.strftime("%Y-%m-%d")
    return ts.strftime("%Y-%m-%d %H:%M:%S")


def _value_table(series: pd.Series, top_n: int | None = None) -> list[str]:
    """Build a markdown value/count table from a series' value counts."""
    counts = series.value_counts(dropna=True)
    if top_n is not None:
        counts = counts.head(top_n)
    rows = ["| Value | Count |", "|-------|-------|"]
    for value, count in counts.items():
        rows.append(f"| {_format_value(value)} | {int(count)} |")
    return rows


def _is_numeric_like(value: Any) -> bool:
    """Return True when a value is a plain number (e.g. an integer code)."""
    try:
        float(str(value).strip())
    except (TypeError, ValueError):
        return False
    return True


def _looks_like_datetime(series: pd.Series) -> bool:
    """Return True for datetime columns or date-like object/string columns."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    if not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
        return False
    sample = series.dropna().head(50)
    if sample.empty:
        return False
    # Ignore plain numbers: pandas would coerce them to epoch timestamps.
    textual = [value for value in sample if not _is_numeric_like(value)]
    if len(textual) < len(sample) * 0.9:
        return False
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parsed = pd.to_datetime(pd.Series(textual), errors="coerce")
    except Exception:  # noqa: BLE001
        return False
    return float(parsed.notna().mean()) >= 0.9


def _categorical_samples(df: pd.DataFrame, datetime_cols: list[str]) -> list[str]:
    """List value samples for low-cardinality columns and top values for strings."""
    out: list[str] = []
    for col in df.columns:
        if col in datetime_cols:
            continue
        series = df[col]
        n_unique = int(series.nunique(dropna=True))
        if n_unique == 0:
            continue
        if n_unique <= _MAX_CATEGORICAL_UNIQUE:
            out.append(f"#### `{col}` ({n_unique} unique value(s))\n")
            out.extend(_value_table(series))
            out.append("")
        elif pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
            out.append(f"#### `{col}` ({n_unique} unique values — top {_TOP_N_VALUES} shown)\n")
            out.extend(_value_table(series, top_n=_TOP_N_VALUES))
            out.append("")
    return out


def _date_ranges(df: pd.DataFrame, datetime_cols: list[str]) -> list[str]:
    """Build a min/max date table for detected datetime columns."""
    if not datetime_cols:
        return []
    out = ["| Column | Min | Max |", "|--------|-----|-----|"]
    for col in datetime_cols:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            series = pd.to_datetime(df[col], errors="coerce")
        non_null = series.dropna()
        if non_null.empty:
            out.append(f"| `{col}` | — | — |")
            continue
        out.append(
            f"| `{col}` | {_format_date(non_null.min())} | {_format_date(non_null.max())} |"
        )
    return out


def _primary_key_candidates(df: pd.DataFrame) -> list[str]:
    """Flag columns with zero missingness and all-unique values as ID candidates."""
    out: list[str] = []
    n_rows = len(df)
    if n_rows == 0:
        return out
    for col in df.columns:
        series = df[col]
        if int(series.isna().sum()) != 0:
            continue
        if int(series.nunique(dropna=True)) == n_rows:
            out.append(
                f"- `{col}`: {n_rows} rows, 0 missing, all values unique "
                "→ potential ID/primary key"
            )
    return out


def profile_data(config: Config, data_inventory: dict[str, Any]) -> str:
    """Generate a markdown data profile from the data inventory and raw data files.

    This is a deterministic, no-LLM operation that produces a `data_profile.md`
    artifact to inform the code-generation agent.
    """
    raw_dir = Path(config.input.raw_data_dir)
    lines = ["# Data Profile\n"]

    # Try to find treatment and outcome variables from the inventory
    treatment_candidates: list[str] = []
    outcome_candidates: list[str] = []
    covariate_candidates: list[str] = []

    for file_info in data_inventory.get("files", []):
        for col in file_info.get("columns", []):
            roles = col.get("role_candidates", [])
            name = col.get("name", "")
            if "treatment" in roles:
                treatment_candidates.append(name)
            if "outcome" in roles:
                outcome_candidates.append(name)
            if "covariate" in roles:
                covariate_candidates.append(name)

    # Read each data file and compute summaries
    for file_info in data_inventory.get("files", []):
        path_str = file_info.get("path", "")
        fmt = file_info.get("format", "")
        if not path_str:
            continue
        path = Path(path_str)
        if not path.is_absolute():
            path = raw_dir / path.name
        if not path.exists():
            continue

        try:
            if fmt == "csv":
                df = pd.read_csv(path)
            elif fmt in ("xlsx", "xls"):
                sheet = file_info.get("sheets", [""])[0] if file_info.get("sheets") else None
                df = pd.read_excel(path, sheet_name=sheet) if sheet else pd.read_excel(path)
            elif fmt == "parquet":
                df = pd.read_parquet(path)
            else:
                continue
        except Exception:  # noqa: BLE001,S112
            continue

        lines.append(f"## File: {path.name}\n")

        # Detect datetime-like columns once for reuse across sections.
        datetime_cols = [col for col in df.columns if _looks_like_datetime(df[col])]

        # Treatment/Control balance
        treat_col = treatment_candidates[0] if treatment_candidates else None
        if treat_col and treat_col in df.columns:
            treat_vals = df[treat_col].dropna()
            treat_n = int((treat_vals == 1).sum())
            ctrl_n = int((treat_vals == 0).sum())
            total = treat_n + ctrl_n
            lines.append("### Treatment/Control Balance")
            lines.append(f"- Treatment n: {treat_n} ({treat_n/total*100:.1f}%)")
            lines.append(f"- Control n: {ctrl_n} ({ctrl_n/total*100:.1f}%)")
            lines.append(f"- Total: {total}\n")
        else:
            lines.append("### Treatment/Control Balance\n- No treatment variable identified.\n")

        # Outcome variables
        if outcome_candidates:
            lines.append("### Outcome Variables\n")
            lines.append("| Variable | N | Missing | Mean | SD | Min | Max |")
            lines.append("|----------|---|---------|------|----|-----|-----|")
            for var in outcome_candidates:
                if var not in df.columns:
                    continue
                series = df[var]
                n = int(series.notna().sum())
                missing = int(series.isna().sum())
                if pd.api.types.is_numeric_dtype(series):
                    mean = series.mean()
                    std = series.std()
                    min_v = series.min()
                    max_v = series.max()
                    lines.append(
                        f"| {var} | {n} | {missing} | {mean:.4f} | {std:.4f} | {min_v:.4f} | {max_v:.4f} |"
                    )
                else:
                    lines.append(f"| {var} | {n} | {missing} | — | — | — | — |")
            lines.append("")

        # Covariates
        if covariate_candidates:
            lines.append("### Covariates\n")
            lines.append("| Variable | Type | Missing | Notes |")
            lines.append("|----------|------|---------|-------|")
            for var in covariate_candidates:
                if var not in df.columns:
                    continue
                series = df[var]
                vtype = "numeric" if pd.api.types.is_numeric_dtype(series) else "categorical"
                missing = int(series.isna().sum())
                notes = []
                if int(series.nunique(dropna=True)) == 1:
                    if missing == 0:
                        notes.append("zero variance")
                    else:
                        notes.append("single non-missing value repeated")
                if missing / len(series) > 0.3:
                    notes.append("high missingness")
                note_str = "; ".join(notes) if notes else "—"
                lines.append(f"| {var} | {vtype} | {missing} | {note_str} |")
            lines.append("")

        # Categorical value samples (coded values matter for code generation)
        sample_lines = _categorical_samples(df, datetime_cols)
        if sample_lines:
            lines.append("### Categorical Value Samples\n")
            lines.extend(sample_lines)
            lines.append("")

        # Date ranges for datetime-like columns
        date_lines = _date_ranges(df, datetime_cols)
        if date_lines:
            lines.append("### Date Ranges\n")
            lines.extend(date_lines)
            lines.append("")

        # Primary key / ID candidates
        pk_lines = _primary_key_candidates(df)
        if pk_lines:
            lines.append("### Potential Primary Keys\n")
            lines.extend(pk_lines)
            lines.append("")

        # Anomalies
        anomalies: list[str] = []
        for col in df.columns:
            series = df[col]
            missing = int(series.isna().sum())
            non_missing = series.dropna()
            n_non_missing_unique = int(non_missing.nunique())
            if n_non_missing_unique == 0:
                anomalies.append(f"- `{col}`: no non-missing values (all {missing} missing)")
            elif n_non_missing_unique == 1:
                value = _format_value(non_missing.iloc[0])
                if missing == 0:
                    anomalies.append(f"- `{col}`: zero variance (constant value `{value}`)")
                else:
                    anomalies.append(
                        f"- `{col}`: single non-missing value `{value}` repeated "
                        f"({missing} missing) — near-constant"
                    )
            if missing / len(series) > 0.5:
                anomalies.append(f"- `{col}`: >50% missing ({missing} of {len(series)})")
        if anomalies:
            lines.append("### Anomalies\n")
            lines.extend(anomalies)
            lines.append("")

    return "\n".join(lines)
