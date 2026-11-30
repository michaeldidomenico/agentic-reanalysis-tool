"""Execute validated analysis specs via LLM-generated code."""
from __future__ import annotations

import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any

from reanalysis_tool.config import Config
from reanalysis_tool.dry_run import dry_run_validate
from reanalysis_tool.prompts import generate_analysis_code_prompt, generate_simplified_analysis_code_prompt

from openai import OpenAI


def execute_spec(
    spec: dict[str, Any],
    workspace: Path,
    data_inventory: dict[str, Any] | None = None,
    model: str = "openai/gpt-4o-mini",
    use_dry_run: bool = True,
    use_llm_review: bool = True,
    review_model: str = "openai/gpt-4o-mini",
    max_retries: int = 0,
) -> dict[str, Any]:
    start = time.time()
    planned_analyses = spec.get("planned_analyses") or []
    if not planned_analyses:
        return _error_result(spec, "No planned_analyses specified in spec.", start)

    # Find data file
    data_files = [f for f in (workspace / "input").rglob("*") if f.is_file() and f.suffix.lower() in {".csv", ".xlsx", ".xls", ".parquet"}]
    if not data_files:
        return _error_result(spec, "No data file found in workspace input.", start)

    data_path = data_files[0]
    # Use passed-in data_inventory if available, otherwise load from workspace
    if data_inventory is None:
        data_inventory = {}
        data_inventory_path = workspace / "input" / "data_inventory.json"
        if data_inventory_path.exists():
            try:
                data_inventory = json.loads(data_inventory_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                pass

    archetype_id = spec.get("archetype", "frequentist_econometrician")

    results = []
    decision_audit: list[dict[str, Any]] = []
    for analysis in planned_analyses:
        result = _run_planned_analysis(
            analysis, spec, data_path, data_inventory, archetype_id, workspace, start,
            model=model, use_dry_run=use_dry_run, use_llm_review=use_llm_review,
            review_model=review_model, max_retries=max_retries,
        )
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


def _run_planned_analysis(
    analysis: dict[str, Any],
    spec: dict[str, Any],
    data_path: Path,
    data_inventory: dict[str, Any],
    archetype_id: str,
    workspace: Path,
    start: float,
    model: str = "openai/gpt-4o-mini",
    use_dry_run: bool = True,
    use_llm_review: bool = True,
    review_model: str = "openai/gpt-4o-mini",
    max_retries: int = 0,
) -> dict[str, Any]:
    last_error = "No attempt made."
    dry_run_issues: list[str] = []
    
    # Build a single-analysis spec for focused code generation
    single_analysis_spec = {
        "run_id": spec.get("run_id"),
        "archetype": spec.get("archetype"),
        "planned_analyses": [analysis],
        "decision_audit": [],
    }
    
    for attempt in range(max_retries + 1):
        dry_run_issues = []  # Reset for each attempt
        try:
            if attempt == 0:
                # First attempt: full prompt with all analysis details
                code_str, usage = generate_analysis_code(
                    single_analysis_spec, data_inventory, data_path, archetype_id, model=model,
                    analysis_specific=True,
                )
            else:
                # Retry with simplified prompt
                code_str, usage = generate_analysis_code(
                    single_analysis_spec, data_inventory, data_path, archetype_id, model=model,
                    analysis_specific=False,
                )
            
            # Save generated code for debugging
            (workspace / "output" / f"generated_code_{analysis.get('id', 'unknown')}.py").write_text(code_str, encoding="utf-8")
            
            # Patch common statsmodels indexing bugs
            code_str = _patch_common_bugs(code_str)
            
            # Dry-run validation
            if use_dry_run:
                valid_columns = []
                for file_info in data_inventory.get("files", []):
                    for col in file_info.get("columns", []):
                        valid_columns.append(col.get("name", ""))
                
                dry_result, final_code = dry_run_validate(
                    code_str,
                    valid_columns=valid_columns,
                    use_llm_review=use_llm_review and attempt == 0,
                    review_model=review_model,
                )
                
                # Collect non-blocking warnings from the validator
                dry_run_issues.extend(dry_result.issues)
                
                if not dry_result.approved:
                    last_error = f"Dry-run validation failed: {'; '.join(dry_result.issues)}"
                    if attempt < max_retries:
                        continue
                    return _error_result_for_analysis(analysis, last_error, start, validation_warnings=dry_run_issues if dry_run_issues else None)
                
                code_str = final_code

            results, error = execute_analysis_code(code_str, data_path, workspace)
            if error or results is None:
                last_error = error or "Execution returned no results."
                if attempt < max_retries:
                    continue
                return _error_result_for_analysis(analysis, last_error, start, validation_warnings=dry_run_issues if dry_run_issues else None)
            
            # Post-execution sanity check
            sanity = _sanity_check_results(results)
            if not sanity["passed"]:
                last_error = f"Post-execution sanity check failed: {sanity['reason']}"
                if attempt < max_retries:
                    continue
                return _error_result_for_analysis(analysis, last_error, start, validation_warnings=dry_run_issues if dry_run_issues else None)
            
            break
        except Exception as exc:
            last_error = str(exc)
            if attempt < max_retries:
                continue
            return _error_result_for_analysis(analysis, last_error, start, validation_warnings=dry_run_issues if dry_run_issues else None)
    else:
        return _error_result_for_analysis(analysis, last_error, start, validation_warnings=dry_run_issues if dry_run_issues else None)

    execution_decisions = [
        {
            "decision_point": "Analysis execution",
            "plan_constraint": str(analysis.get("statistical_method", {}).get("exact_text", "")),
            "archetype_guidance": f"Archetype: {archetype_id}",
            "options_considered": ["LLM-generated implementation"],
            "choice": "LLM-generated code execution",
            "rationale": "Executor generates and runs analysis code via LLM based on the analysis spec.",
            "data_evidence": f"Data file: {data_path.name}; N={results.get('n_analytic', 'N/A')}",
        }
    ]

    def _safe_float(val, default):
        if val is None:
            return default
        try:
            fval = float(val)
            if math.isnan(fval) or math.isinf(fval):
                return default
            return round(fval, 6)
        except (TypeError, ValueError):
            return default

    ci = results.get("confidence_interval") or [0.0, 0.0]
    if not isinstance(ci, (list, tuple)) or len(ci) < 2:
        ci = [0.0, 0.0]

    return {
        "analysis_id": analysis.get("id", "unknown"),
        "analysis_name": analysis.get("name", "Unknown analysis"),
        "section": analysis.get("section", ""),
        "outcome": str(analysis.get("outcome", {}).get("plan_label", "")),
        "outcome_exact_text": str(analysis.get("outcome", {}).get("exact_text", "")),
        "estimand": str(analysis.get("estimand", "")),
        "hypothesis_test": str(analysis.get("hypothesis_test", "")),
        "other_notes": [str(n) for n in analysis.get("other_notes", [])],
        "estimate": _safe_float(results.get("estimate"), 0.0),
        "standard_error": _safe_float(results.get("standard_error"), 0.0),
        "confidence_interval": [_safe_float(ci[0], 0.0), _safe_float(ci[1], 0.0)],
        "p_value": _safe_float(results.get("p_value"), 1.0),
        "n": int(results.get("n_analytic") or 0),
        "n_excluded": 0,
        "n_missing_dropped": 0,
        "n_analytic": int(results.get("n_analytic") or 0),
        "applied_exclusions": [],
        "decision_audit": execution_decisions,
        "validation_warnings": dry_run_issues,
        "model_summary": str(results.get("model_summary", "")),
    }


def _patch_common_bugs(code_str: str) -> str:
    """Patch common LLM-generated code bugs."""
    # Fix integer indexing on statsmodels results
    # After sm.add_constant(), coefficients are indexed by name ('const', 'treatment')
    # not by integer position.
    
    # Only patch if 'treatment' column exists in the code
    if 'treatment' not in code_str:
        return code_str
    
    # Replace integer indexing with label-based indexing
    # [1] is typically the treatment coefficient
    # [0] is typically the intercept/const
    replacements = [
        ("model.bse[1]", "model.bse['treatment']"),
        ("model.pvalues[1]", "model.pvalues['treatment']"),
        ("model.params[1]", "model.params['treatment']"),
        ("results.bse[1]", "results.bse['treatment']"),
        ("results.pvalues[1]", "results.pvalues['treatment']"),
        ("results.params[1]", "results.params['treatment']"),
        ("model.bse[0]", "model.bse['const']"),
        ("model.pvalues[0]", "model.pvalues['const']"),
        ("model.params[0]", "model.params['const']"),
        ("results.bse[0]", "results.bse['const']"),
        ("results.pvalues[0]", "results.pvalues['const']"),
        ("results.params[0]", "results.params['const']"),
    ]
    
    for old, new in replacements:
        code_str = code_str.replace(old, new)
    
    return code_str


def _sanity_check_results(results: dict[str, Any]) -> dict[str, Any]:
    """Post-execution sanity check on results."""
    if not results:
        return {"passed": False, "reason": "Empty results"}
    
    required = ["estimate", "standard_error", "p_value", "n_analytic", "confidence_interval"]
    for field in required:
        val = results.get(field)
        if val is None:
            return {"passed": False, "reason": f"Missing or null {field}"}
        if field == "confidence_interval":
            if not isinstance(val, (list, tuple)) or len(val) < 2:
                return {"passed": False, "reason": "Invalid confidence_interval"}
            continue
        if field == "n_analytic":
            try:
                n = int(val)
                if n <= 0:
                    return {"passed": False, "reason": f"n_analytic must be positive, got {n}"}
            except (TypeError, ValueError):
                return {"passed": False, "reason": f"n_analytic is not an integer: {val}"}
            continue
        try:
            fval = float(val)
            if math.isnan(fval) or math.isinf(fval):
                return {"passed": False, "reason": f"{field} is NaN or Inf"}
        except (TypeError, ValueError):
            return {"passed": False, "reason": f"{field} is not numeric: {val}"}
    
    return {"passed": True, "reason": ""}


def generate_analysis_code(
    spec: dict[str, Any],
    data_inventory: dict[str, Any],
    data_path: Path,
    archetype_id: str,
    model: str = "openai/gpt-4o-mini",
    analysis_specific: bool = True,
) -> tuple[str, dict[str, Any]]:
    api_key = __import__("os").environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise OSError("OPENROUTER_API_KEY is not set.")

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )

    if analysis_specific:
        prompt = generate_analysis_code_prompt(spec, data_inventory, str(data_path), archetype_id)
    else:
        prompt = generate_simplified_analysis_code_prompt(spec, data_inventory, str(data_path), archetype_id)

    response = client.chat.completions.create(
        model=model,
        temperature=0.7,
        max_tokens=4096,
        messages=[
            {"role": "system", "content": "You are a research methods assistant. Return only valid Python code."},
            {"role": "user", "content": prompt},
        ],
    )

    raw_usage = response.usage or {}
    if isinstance(raw_usage, dict):
        usage = {
            "prompt_tokens": raw_usage.get("prompt_tokens", 0) or 0,
            "completion_tokens": raw_usage.get("completion_tokens", 0) or 0,
            "total_tokens": raw_usage.get("total_tokens", 0) or 0,
            "cost": raw_usage.get("cost", 0.0) or 0.0,
            "cost_currency": "USD",
            "model": model,
        }
    else:
        usage = {
            "prompt_tokens": getattr(raw_usage, "prompt_tokens", 0) or 0,
            "completion_tokens": getattr(raw_usage, "completion_tokens", 0) or 0,
            "total_tokens": getattr(raw_usage, "total_tokens", 0) or 0,
            "cost": getattr(raw_usage, "cost", 0.0) or 0.0,
            "cost_currency": "USD",
            "model": model,
        }

    content = response.choices[0].message.content or ""
    # Strip markdown fences if present
    if content.startswith("```"):
        content = "\n".join(content.splitlines()[1:])
    if content.endswith("```"):
        content = "\n".join(content.splitlines()[:-1])
    code_str = content.strip()

    if not code_str:
        raise ValueError("LLM returned empty code.")

    # Ensure required imports are present
    code_str = _ensure_imports(code_str)

    return code_str, usage


def _ensure_imports(code_str: str) -> str:
    """Ensure required imports are present in generated code."""
    required_imports = {"math": "import math"}
    existing_imports = set()
    for line in code_str.splitlines():
        stripped = line.strip()
        if stripped.startswith("import ") or stripped.startswith("from "):
            parts = stripped.split()
            if len(parts) >= 2:
                module = parts[1].split('.')[0]
                existing_imports.add(module)

    additions = []
    for module, import_stmt in required_imports.items():
        if module not in existing_imports:
            additions.append(import_stmt)

    if additions:
        return "\n".join(additions) + "\n" + code_str
    return code_str


def execute_analysis_code(
    code_str: str,
    data_path: Path,
    workspace: Path,
) -> tuple[dict[str, Any] | None, str | None]:
    try:
        result = subprocess.run(
            ["python3", "-c", code_str],
            capture_output=True,
            text=True,
            timeout=30,
            cwd=str(workspace),
            env={
                "PATH": "/usr/bin:/bin",
                "HOME": str(workspace),
                "PYTHONPATH": "/home/vscode/.local/lib/python3.14/site-packages",
            },
        )
    except subprocess.TimeoutExpired:
        (workspace / "output" / "generated_code.py").write_text(code_str, encoding="utf-8")
        return None, "Code execution timed out after 30 seconds."
    except Exception as exc:
        (workspace / "output" / "generated_code.py").write_text(code_str, encoding="utf-8")
        return None, f"Code execution failed: {exc}"

    # Save code and output for debugging
    (workspace / "output" / "generated_code.py").write_text(code_str, encoding="utf-8")
    (workspace / "output" / "generated_stdout.txt").write_text(result.stdout, encoding="utf-8")
    (workspace / "output" / "generated_stderr.txt").write_text(result.stderr, encoding="utf-8")

    if result.returncode != 0:
        return None, f"Code execution failed with return code {result.returncode}: {result.stderr[:500]}"

    stdout = result.stdout.strip()
    if not stdout:
        return None, "Code execution produced no output."

    try:
        results = json.loads(stdout)
    except json.JSONDecodeError:
        return None, f"Code execution produced invalid JSON: {stdout[:200]}"

    required_fields = ["estimate", "standard_error", "p_value", "n_analytic", "confidence_interval"]
    missing = [f for f in required_fields if f not in results]
    if missing:
        return None, f"Results missing required fields: {missing}"

    return results, None


def _classify_results(results: list[dict[str, Any]]) -> str:
    if not results:
        return "null"
    first = results[0]
    return _classify(first.get("p_value", 1.0), first.get("estimate", 0.0), first.get("standard_error", 0.0))


def _classify(p_value: float, estimate: float, se: float) -> str:
    if p_value is None or estimate is None:
        return "null"
    try:
        pval = float(p_value)
        est = float(estimate)
    except (TypeError, ValueError):
        return "null"
    if pval < 0.05:
        if est > 0:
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


def _error_result_for_analysis(analysis: dict[str, Any], message: str, start: float, validation_warnings: list[str] | None = None) -> dict[str, Any]:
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
        "validation_warnings": validation_warnings or [],
        "error": message,
    }
