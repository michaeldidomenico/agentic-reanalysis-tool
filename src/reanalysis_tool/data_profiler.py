"""Deterministic data profiling for code generation context."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from reanalysis_tool.config import Config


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
                if series.nunique() == 1:
                    notes.append("zero variance")
                if missing / len(series) > 0.3:
                    notes.append("high missingness")
                note_str = "; ".join(notes) if notes else "—"
                lines.append(f"| {var} | {vtype} | {missing} | {note_str} |")
            lines.append("")

        # Anomalies
        anomalies: list[str] = []
        for col in df.columns:
            series = df[col]
            if series.nunique() == 1:
                anomalies.append(f"- `{col}`: zero variance (constant value)")
            if series.isna().sum() / len(series) > 0.5:
                anomalies.append(f"- `{col}`: >50% missing")
        if anomalies:
            lines.append("### Anomalies\n")
            lines.extend(anomalies)
            lines.append("")

    return "\n".join(lines)
