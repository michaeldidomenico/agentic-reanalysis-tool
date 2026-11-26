"""Execute validated analysis specs."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats


def execute_spec(
    spec: dict[str, Any],
    workspace: Path,
) -> dict[str, Any]:
    start = time.time()
    planned_analyses = spec.get("planned_analyses") or []
    if not planned_analyses:
        return _error_result(spec, "No planned_analyses specified in spec.", start)

    results = []
    decision_audit: list[dict[str, Any]] = []
    for analysis in planned_analyses:
        result = _run_planned_analysis(analysis, workspace, start)
        results.append(result)
        decision_audit.extend(result.pop("decision_audit", []))

    elapsed = round(time.time() - start, 3)
    return {
        "schema_version": "1.0",
        "run_id": str(spec.get("run_id", "unknown")),
        "validation_status": "accepted",
        "primary_results": results,
        "decision_audit": decision_audit,
        "conclusion_classification": _classify_results(results),
        "execution_time_seconds": elapsed,
    }


def _run_planned_analysis(analysis: dict[str, Any], workspace: Path, start: float) -> dict[str, Any]:
    model_type = _model_family(analysis)
    outcome = ((analysis.get("outcome") or {}).get("mapped_variable") or "").lower()
    treatment = ((analysis.get("treatment_variable") or {}).get("mapped_variable") or "").lower()
    file_rel = (((analysis.get("outcome") or {}).get("file")) or (((analysis.get("treatment_variable") or {}).get("file")) or "")).lower()

    candidates = [
        workspace / "input" / file_rel,
        workspace / "input" / (file_rel.replace(".xlsx", ".csv") if file_rel.endswith(".xlsx") else file_rel + ".csv"),
    ]
    data_path = next((p for p in candidates if p.exists()), None)
    if data_path is None:
        return _error_result_for_analysis(analysis, f"Data file not found: {file_rel}", start)

    if data_path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(data_path)
    else:
        df = pd.read_csv(data_path)

    col_map = {c.lower().strip(): c for c in df.columns}
    outcome_col = col_map.get(outcome)
    treatment_col = col_map.get(treatment)
    if not outcome_col or not treatment_col:
        return _error_result_for_analysis(
            analysis,
            f"Mapped variables not found in data. outcome={outcome}, treatment={treatment}",
            start,
        )

    n_total = len(df)

    # Apply exclusion criteria from the plan
    valid = df[[outcome_col, treatment_col]].copy()
    applied_exclusions: list[str] = []
    for exc in analysis.get("exclusion_criteria", []):
        new_valid = _apply_exclusion(valid, exc, outcome_col, treatment_col)
        if len(new_valid) < len(valid):
            applied_exclusions.append(exc)
        valid = new_valid

    n_before_missing = len(valid)
    valid = valid.dropna(subset=[outcome_col, treatment_col])
    n_analytic = len(valid)

    missing_data_decision = _decide_missing_data_strategy(analysis, df, outcome_col, n_before_missing, n_analytic)
    outlier_decision = _decide_outlier_strategy(analysis, df, outcome_col)

    if n_analytic == 0:
        return _error_result_for_analysis(analysis, "Empty analytic sample after exclusions and dropping missing values.", start)

    y = valid[outcome_col].astype(float)
    x = valid[treatment_col].astype(int)

    results = _run_model(model_type, y, x, analysis)

    execution_decisions = [
        {
            "decision_point": "Missing data strategy",
            "plan_constraint": "; ".join(analysis.get("exclusion_criteria", [])),
            "archetype_guidance": _archetype_guidance_text(analysis),
            "options_considered": missing_data_decision["options"],
            "choice": missing_data_decision["choice"],
            "rationale": missing_data_decision["rationale"],
            "data_evidence": f"Total N={n_total}, after exclusions N={n_before_missing}, after dropping missing N={n_analytic}; missing_rate={(1 - n_analytic / max(n_before_missing, 1)):.2%}",
        },
        {
            "decision_point": "Outlier handling",
            "plan_constraint": "; ".join(analysis.get("other_notes", [])),
            "archetype_guidance": _archetype_guidance_text(analysis),
            "options_considered": outlier_decision["options"],
            "choice": outlier_decision["choice"],
            "rationale": outlier_decision["rationale"],
            "data_evidence": outlier_decision["evidence"],
        },
    ]

    return {
        "analysis_id": analysis.get("id", "unknown"),
        "analysis_name": analysis.get("name", "Unknown analysis"),
        "section": analysis.get("section", ""),
        "outcome": str(analysis.get("outcome", {}).get("plan_label", outcome_col)),
        "outcome_exact_text": str(analysis.get("outcome", {}).get("exact_text", "")),
        "estimand": str(analysis.get("estimand", "")),
        "hypothesis_test": str(analysis.get("hypothesis_test", "")),
        "other_notes": [str(n) for n in analysis.get("other_notes", [])],
        "estimate": round(float(results["estimate"]), 6),
        "standard_error": round(float(results["se"]), 6),
        "confidence_interval": [
            round(float(results["estimate"]) - 1.96 * float(results["se"]), 6),
            round(float(results["estimate"]) + 1.96 * float(results["se"]), 6),
        ],
        "p_value": round(float(results["p_value"]), 6),
        "n": n_total,
        "n_excluded": n_total - n_before_missing,
        "n_missing_dropped": n_before_missing - n_analytic,
        "n_analytic": n_analytic,
        "applied_exclusions": applied_exclusions,
        "decision_audit": execution_decisions,
    }


def _archetype_guidance_text(analysis: dict[str, Any]) -> str:
    # archetype is on the spec; include it for audit traceability
    return f"Archetype: {analysis.get('archetype', 'unknown')}"


def _decide_missing_data_strategy(analysis: dict[str, Any], df: pd.DataFrame, outcome_col: str, n_before: int, n_analytic: int) -> dict[str, Any]:
    # Execution-side decision: did we drop missing, and was that the only option?
    options = ["complete_case", "available_case", "imputation"]
    if n_analytic < n_before:
        choice = "complete_case"
        rationale = "Executor drops rows with missing outcome/treatment after applying plan exclusion criteria."
    else:
        choice = "complete_case"
        rationale = "No missing values observed in outcome or treatment after plan exclusions."
    return {
        "options": options,
        "choice": choice,
        "rationale": rationale,
        "evidence": f"Outcome column '{outcome_col}' missing after exclusions: {n_before - n_analytic} rows",
    }


def _decide_outlier_strategy(analysis: dict[str, Any], df: pd.DataFrame, outcome_col: str) -> dict[str, Any]:
    options = ["keep_all", "winsorize_5pct", "remove_outliers"]
    # Heuristic: if extreme values exist, note them; executor currently keeps all
    col = df[outcome_col] if outcome_col in df.columns else pd.Series(dtype=float)
    q1, q99 = col.quantile(0.01), col.quantile(0.99)
    extreme = int(((col < q1) | (col > q99)).sum()) if not col.empty else 0
    evidence = f"Outcome column '{outcome_col}' has {extreme} values outside 1st-99th percentile range"
    return {
        "options": options,
        "choice": "keep_all",
        "rationale": "No explicit outlier rule in plan; executor preserves full sample.",
        "evidence": evidence,
    }


def _model_family(analysis: dict[str, Any]) -> str:
    method = analysis.get("statistical_method", {})
    if isinstance(method, dict):
        return str(method.get("model_family", "difference_in_means"))
    return str(method)


def _apply_exclusion(df: pd.DataFrame, exclusion_text: str, outcome_col: str, treatment_col: str) -> pd.DataFrame:
    """Best-effort application of exclusion criteria described in plan text.

    This is intentionally conservative: if the exclusion cannot be implemented
    from available data columns, it is noted but not enforced.
    """
    text = exclusion_text.lower()
    if ">75% missing" in text or ">=75% missing" in text or "75% missing" in text:
        # Plan defines missingness thresholds via valid_* indicators or missing rates
        valid_col = None
        for col in df.columns:
            cl = col.lower()
            if cl.startswith("valid_") and outcome_col.lower().replace(" ", "_") in cl:
                valid_col = col
                break
        if valid_col and valid_col in df.columns:
            return df[df[valid_col] == 1]
    if "non-personalized letters" in text or "non-personalized" in text:
        # Exclusion depends on external data not present in dataset
        pass
    return df


def _run_model(model_type: str, y: pd.Series, x: pd.Series, analysis: dict[str, Any]) -> dict[str, Any]:
    if model_type == "difference_in_means":
        treat = x == 1
        control = x == 0
        mean_t = y[treat].mean()
        mean_c = y[control].mean()
        estimate = mean_t - mean_c
        se = float(y[treat].std() / (treat.sum() ** 0.5) + y[control].std() / (control.sum() ** 0.5))
        if se == 0:
            se = 1e-9
        t_stat = estimate / se
        p_value = float(2 * (1 - stats.norm.cdf(abs(t_stat))))
        return {"estimate": estimate, "se": se, "p_value": p_value}

    if model_type == "linear_regression":
        X = sm.add_constant(x)
        model = sm.OLS(y, X).fit()
        coef = model.params.iloc[1]
        se = model.bse.iloc[1]
        p = model.pvalues.iloc[1]
        return {"estimate": float(coef), "se": float(se), "p_value": float(p)}

    if model_type == "logistic_regression":
        y_bin = (y > y.median()).astype(int)
        X = sm.add_constant(x)
        try:
            model = sm.Logit(y_bin, X).fit(disp=False)
            coef = model.params.iloc[1]
            se = model.bse.iloc[1]
            p = model.pvalues.iloc[1]
            return {"estimate": float(coef), "se": float(se), "p_value": float(p)}
        except Exception: # BLE001 allowed for model fallback
            model = sm.OLS(y_bin, X).fit()
            coef = model.params.iloc[1]
            se = model.bse.iloc[1]
            p = model.pvalues.iloc[1]
            return {"estimate": float(coef), "se": float(se), "p_value": float(p)}

    raise ValueError(f"Unsupported model type: {model_type}")


def _classify_results(results: list[dict[str, Any]]) -> str:
    if not results:
        return "null"
    first = results[0]
    return _classify(first.get("p_value", 1.0), first.get("estimate", 0.0), first.get("standard_error", 0.0))


def _classify(p_value: float, estimate: float, se: float) -> str:
    if float(p_value) < 0.05:
        if float(estimate) > 0:
            return "positive_statistically_significant"
        return "negative_statistically_significant"
    return "null"


def _error_result(spec: dict[str, Any], message: str, start: float) -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "run_id": str(spec.get("run_id", "unknown")),
        "validation_status": "failed_execution",
        "primary_results": [],
        "decision_audit": [],
        "conclusion_classification": "null",
        "execution_time_seconds": round(time.time() - start, 3),
        "error": message,
    }


def _error_result_for_analysis(analysis: dict[str, Any], message: str, start: float) -> dict[str, Any]:
    return {
        "analysis_id": analysis.get("id", "unknown"),
        "analysis_name": analysis.get("name", "Unknown analysis"),
        "outcome": str(analysis.get("outcome", {}).get("plan_label", "")),
        "estimand": str(analysis.get("estimand", "")),
        "hypothesis_test": str(analysis.get("hypothesis_test", "")),
        "other_notes": [str(n) for n in analysis.get("other_notes", [])],
        "estimate": None,
        "standard_error": None,
        "confidence_interval": [None, None],
        "p_value": None,
        "n": 0,
        "n_excluded": 0,
        "n_missing_dropped": 0,
        "n_analytic": 0,
        "applied_exclusions": [],
        "decision_audit": [],
        "error": message,
    }
