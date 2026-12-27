"""Thin runtime library provided to the agent for safe, incremental analysis execution."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def load_data(path: str | Path) -> dict[str, Any]:
    """Load data from CSV, Excel, or Parquet.

    Returns:
        {
            "df": pd.DataFrame,
            "schema": {
                "columns": [{"name": str, "dtype": str, "n_unique": int, "missing": int}],
                "n_rows": int,
                "n_cols": int,
            },
            "path": str,
        }
    """
    p = Path(path)
    if p.suffix.lower() == ".csv":
        df = pd.read_csv(p, low_memory=False)
    elif p.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(p)
    elif p.suffix.lower() in {".parquet", ".pq"}:
        df = pd.read_parquet(p)
    else:
        raise ValueError(f"Unsupported format: {p.suffix}")

    schema = {
        "columns": [
            {
                "name": str(col),
                "dtype": str(df[col].dtype),
                "n_unique": int(df[col].nunique()),
                "missing": int(df[col].isna().sum()),
            }
            for col in df.columns
        ],
        "n_rows": len(df),
        "n_cols": len(df.columns),
    }

    return {"df": df, "schema": schema, "path": str(p)}


def get_schema(frame: pd.DataFrame) -> dict[str, Any]:
    """Return a JSON-safe schema summary for a DataFrame already in memory."""
    return {
        "columns": [
            {
                "name": str(col),
                "dtype": str(frame[col].dtype),
                "n_unique": int(frame[col].nunique()),
                "missing": int(frame[col].isna().sum()),
            }
            for col in frame.columns
        ],
        "n_rows": len(frame),
        "n_cols": len(frame.columns),
    }


def write_results(path: str | Path, obj: dict[str, Any]) -> None:
    """Write a results object to JSON. This is the ONLY allowed file-write path."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def fit_ols(y, X, **kwargs) -> dict[str, Any]:
    """Thin wrapper around statsmodels OLS.

    Returns a dict with params, pvalues, conf_int, rsquared, and nobs.
    """
    import statsmodels.api as sm

    X = sm.add_constant(X, has_constant="add")
    model = sm.OLS(y, X).fit()
    return {
        "params": model.params.to_dict(),
        "pvalues": model.pvalues.to_dict(),
        "conf_int": model.conf_int().to_dict(),
        "rsquared": float(model.rsquared),
        "nobs": int(model.nobs),
        "summary": str(model.summary()),
    }


def fit_logit(y, X, **kwargs) -> dict[str, Any]:
    """Thin wrapper around statsmodels Logit."""
    import statsmodels.api as sm

    X = sm.add_constant(X, has_constant="add")
    model = sm.Logit(y, X).fit(disp=False)
    return {
        "params": model.params.to_dict(),
        "pvalues": model.pvalues.to_dict(),
        "conf_int": model.conf_int().to_dict(),
        "llf": float(model.llf),
        "nobs": int(model.nobs),
        "summary": str(model.summary()),
    }
