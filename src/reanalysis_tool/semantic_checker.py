"""Deterministic semantic validation of generated analysis code.

Runs the data-preparation portion of the code (up to but not including
the first ``.fit()`` call) inside a sandbox and inspects intermediate
dataframes for common logical failures before any model fitting occurs.
"""
from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

_IMPORT_RE = re.compile(r"(?:^|\n)\s*(?:import|from)\s")


def _extract_prep_code(code_str: str) -> str | None:
    """Return the code up to (but not including) the first model-fit call.

    Handles multiple library styles (statsmodels, scipy, sklearn).
    """
    lines = code_str.splitlines()
    fit_keywords = [".fit(", "linregress(", "ttest_ind(", "ols("]
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        for kw in fit_keywords:
            if kw in stripped:
                return "\n".join(lines[:i])
    return None


def _run_prep_in_subprocess(prep_code: str, sample_path: Path, timeout: int = 30) -> tuple[int, str]:
    """Execute preparation code against *sample_path* in isolation.

    Appends a short inspection block that dumps dataframe shapes,
    missingness summaries, and unique-value counts for every variable
    named in ``_DIAG_VARS`` or appearing in any ``df.*`` assignment.
    """
    probe = """
import pandas as pd, json, sys
_diag = {}
for _k, _v in dict(globals()).items():
    if isinstance(_v, pd.DataFrame):
        _d = {"shape": list(_v.shape), "columns": list(_v.columns)}
        for _c in _v.columns:
            _s = _v[_c].dropna()
            if _s.empty:
                _d[_c] = {"non_null": 0, "nunique": 0, "dtype": str(_v[_c].dtype)}
            else:
                _counts = _v[_c].value_counts()
                _d[_c] = {
                    "non_null": int(_s.shape[0]),
                    "nunique": int(_v[_c].nunique()),
                    "dtype": str(_v[_c].dtype),
                    "top_values": [
                        {"value": str(idx), "count": int(c)}
                        for idx, c in _counts.head(5).items()
                    ],
                }
        _diag[_k] = _d
print(json.dumps(_diag, default=str))
sys.stdout.flush()
"""

    source = prep_code + "\n" + probe

    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as fh:
        fh.write(source)
        fh.flush()
        tmp = fh.name

    try:
        result = subprocess.run(
            [sys.executable, tmp],
            check=False, capture_output=True, text=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return -1, "timed out"
    finally:
        Path(tmp).unlink(missing_ok=True)

    if result.returncode != 0:
        return result.returncode, (result.stderr or "")[-800:]
    return 0, result.stdout


def semantic_check(code_str: str, sample_path: Path, *, min_n: int = 10, timeout: int = 30) -> list[dict[str, Any]]:
    """Validate generated code semantically before model fitting.

    Returns a list of findings dicts with keys ``severity`` ("critical" /
    "warning"), ``message``, and optional ``detail``.  An empty list
    means all checks passed.
    """
    prep_code = _extract_prep_code(code_str)
    if prep_code is None:
        return [{"severity": "warning", "message": "Cannot locate model-fitting call; cannot perform semantic check."}]

    rc, output = _run_prep_in_subprocess(prep_code, sample_path, timeout=timeout)
    if rc != 0:
        return [{"severity": "critical", "message": "Data-preparation code failed to execute.", "detail": output[:500]}]

    # Try parsing the JSON diagnostic payload
    import json
    diag: dict[str, Any] = {}
    for line in reversed(output.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                diag = json.loads(line)
                break
            except json.JSONDecodeError:
                continue

    if not diag:
        return [{"severity": "warning", "message": "Could not parse intermediate-state diagnostic output."}]

    findings: list[dict[str, Any]] = []

    for df_name, info in diag.items():
        shape = info.get("shape", [])
        if not shape or len(shape) < 2:
            continue
        n_rows, _n_cols = shape[0], shape[1]
        cols_info = {k: v for k, v in info.items() if isinstance(v, dict) and "non_null" in v}

        # ---- empty dataframe ----
        if n_rows == 0:
            findings.append({
                "severity": "critical",
                "message": f"DataFrame '{df_name}' is empty (0 rows). All observations were dropped by filtering or exclusions.",
                "detail": "Check your exclusion-rule thresholds. After all filters, no data remains for model fitting.",
            })
            continue

        # ---- very small sample ----
        if n_rows < min_n:
            findings.append({
                "severity": "critical",
                "message": f"DataFrame '{df_name}' has only {n_rows} rows after filtering (minimum {min_n}).",
                "detail": "Your exclusion criteria may be too aggressive, or the sample subset is too restrictive.",
            })

        # ---- all-NaN columns ----
        for cname, cinfo in cols_info.items():
            nn = cinfo.get("non_null", 0)
            if nn == 0:
                findings.append({
                    "severity": "critical",
                    "message": f"Column '{cname}' in '{df_name}' is entirely NaN ({n_rows} rows).",
                    "detail": "A derivation or merge produced no values. The model will drop all observations.",
                })
            elif cinfo.get("nunique", 0) <= 1 and n_rows > 1:
                top = cinfo.get("top_values", [])
                val_repr = top[0]["value"] if top else "?"
                findings.append({
                    "severity": "critical",
                    "message": f"Column '{cname}' in '{df_name}' is constant (= {val_repr}) across all {n_rows} rows.",
                    "detail": "Constant columns cause rank deficiency in regression formulas with fixed effects or covariates.",
                })

        # ---- treatment arm imbalance ----
        treat_candidates = [c for c in cols_info if "treat" in c.lower()]
        for tc in treat_candidates:
            tvs = cols_info[tc].get("top_values", [])
            vals_present = {str(v["value"]) for v in tvs}
            if "0" not in vals_present or "1" not in vals_present:
                findings.append({
                    "severity": "critical",
                    "message": f"Treatment column '{tc}' has only one level present after filtering (values seen: {sorted(vals_present)}).",
                    "detail": "Both treatment=0 and treatment=1 must be present for identification.",
                })

        # ---- categorical with single level that looks like a fixed effect ----
        for cname, cinfo in cols_info.items():
            if cinfo.get("nunique", 999) <= 1 and cinfo.get("non_null", 0) > 0:
                # Already flagged above as constant
                pass

    return findings
