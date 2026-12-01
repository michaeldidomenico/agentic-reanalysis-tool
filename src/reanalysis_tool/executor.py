"""Execute per-run agent loop: generate code, security scan, execute, debug, validate."""
from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from openai import OpenAI

from reanalysis_tool.config import Config
from reanalysis_tool.data_profiler import profile_data
from reanalysis_tool.prompts import code_generation_prompt, debug_fix_prompt
from reanalysis_tool.security_scanner import scan as security_scan


def execute_run(
    config: Config,
    workspace: Path,
    plan_extraction: str,
    data_inventory: dict[str, Any],
    archetype_id: str,
    code_model: str | None = None,
) -> dict[str, Any]:
    """Run the per-run agent loop.

    Returns a results dict compatible with results.json schema.
    """
    start = time.time()
    effective_model = code_model or config.llm.code_model
    debug_retries = config.execution.debug_retries
    timeout = config.execution.timeout_seconds

    # Generate data profile
    data_profile = profile_data(config, data_inventory)

    # Find data file path
    data_files = [f for f in (workspace / "input").rglob("*") if f.is_file() and f.suffix.lower() in {".csv", ".xlsx", ".xls", ".parquet"}]
    if not data_files:
        return _error_result(workspace, "No data file found in workspace input.", start)

    data_path = data_files[0]

    # Write data profile to workspace
    profile_path = workspace / "work" / "data_profile.md"
    profile_path.write_text(data_profile, encoding="utf-8")

    # Agent loop
    llm_calls = 0
    total_tokens = 0
    total_cost = 0.0
    last_error = "No attempt made."

    # Step 1: Code generation
    code_str, usage = _generate_code(
        config, workspace, plan_extraction, data_inventory, data_profile,
        data_path, archetype_id, effective_model,
    )
    llm_calls += 1
    total_tokens += usage.get("total_tokens", 0)
    total_cost += usage.get("cost", 0.0)

    # Write generated code
    code_path = workspace / "work" / "analysis.py"
    code_path.write_text(code_str, encoding="utf-8")

    # Step 2: Security scan
    if config.execution.security_scan:
        sec_issues = security_scan(code_str)
        if sec_issues:
            error_msg = f"Security scan failed: {'; '.join(sec_issues)}"
            _write_artifacts(workspace, code_str, "", error_msg, start, llm_calls, total_tokens, total_cost, effective_model, archetype_id, debug_retries, "rejected")
            return _make_error_result(workspace, error_msg, start, llm_calls, total_tokens, total_cost, effective_model, archetype_id, debug_retries, "rejected")

    # Step 3: Execute
    results, error = _execute_code(code_str, data_path, workspace, timeout)
    if error:
        last_error = error

    # Track 1: Debug retry for execution failures only (retry 1)
    if results is None and debug_retries >= 1:
        fix_code, fix_usage = _debug_fix(
            config, workspace, plan_extraction, data_inventory, data_profile,
            data_path, code_str, last_error, archetype_id, effective_model,
            simplify=False,
        )
        llm_calls += 1
        total_tokens += fix_usage.get("total_tokens", 0)
        total_cost += fix_usage.get("cost", 0.0)

        code_str = fix_code
        code_path.write_text(code_str, encoding="utf-8")

        # Security scan
        if config.execution.security_scan:
            sec_issues = security_scan(code_str)
            if sec_issues:
                last_error = f"Security scan failed after debug: {'; '.join(sec_issues)}"
            else:
                results, error = _execute_code(code_str, data_path, workspace, timeout)
                if error:
                    last_error = error

    # Step 5: Validate results
    validation_error = None
    if results is not None:
        sanity = _sanity_check_results(results)
        if not sanity["passed"]:
            validation_error = f"Post-execution sanity check failed: {sanity['reason']}"
        else:
            valid_columns = _get_valid_columns(data_inventory)
            invalid_outcomes = []
            for res in results:
                outcome = res.get("outcome")
                if outcome and outcome not in valid_columns:
                    invalid_outcomes.append(outcome)
            if invalid_outcomes:
                validation_error = f"Invalid outcome column(s): {', '.join(invalid_outcomes)}. Valid columns: {', '.join(sorted(valid_columns))}"

    # Track 2: Debug retry for validation failures (retry 2)
    if validation_error and debug_retries >= 2:
        fix_code, fix_usage = _debug_fix(
            config, workspace, plan_extraction, data_inventory, data_profile,
            data_path, code_str, validation_error, archetype_id, effective_model,
            simplify=False,
        )
        llm_calls += 1
        total_tokens += fix_usage.get("total_tokens", 0)
        total_cost += fix_usage.get("cost", 0.0)

        code_str = fix_code
        code_path.write_text(code_str, encoding="utf-8")

        # Security scan
        if config.execution.security_scan:
            sec_issues = security_scan(code_str)
            if sec_issues:
                validation_error = f"Security scan failed after validation debug: {'; '.join(sec_issues)}"
                results = None
            else:
                results, error = _execute_code(code_str, data_path, workspace, timeout)
                if error:
                    validation_error = error
                    results = None
                else:
                    # Re-validate
                    sanity = _sanity_check_results(results)
                    if not sanity["passed"]:
                        validation_error = f"Post-execution sanity check failed after retry: {sanity['reason']}"
                    else:
                        valid_columns = _get_valid_columns(data_inventory)
                        invalid_outcomes = []
                        for res in results:
                            outcome = res.get("outcome")
                            if outcome and outcome not in valid_columns:
                                invalid_outcomes.append(outcome)
                        if invalid_outcomes:
                            validation_error = f"Invalid outcome column(s) after retry: {', '.join(invalid_outcomes)}. Valid columns: {', '.join(sorted(valid_columns))}"
                        else:
                            validation_error = None

    # Final rejection
    if results is None or validation_error:
        error_msg = validation_error or last_error or "Unknown error"
        _write_artifacts(workspace, code_str, "", error_msg, start, llm_calls, total_tokens, total_cost, effective_model, archetype_id, debug_retries, "failed_execution")
        return _make_error_result(workspace, error_msg, start, llm_calls, total_tokens, total_cost, effective_model, archetype_id, debug_retries, "failed_execution")

    # Extract and write DECISIONS.md
    all_decision_notes = []
    for res in results:
        all_decision_notes.extend(res.get("decision_notes", []))
    decisions_md = "\n".join(all_decision_notes) if all_decision_notes else ""
    (workspace / "work" / "DECISIONS.md").write_text(decisions_md, encoding="utf-8")

    # Step 6: Write final artifacts
    _write_artifacts(workspace, code_str, json.dumps(results, indent=2), "", start, llm_calls, total_tokens, total_cost, effective_model, archetype_id, debug_retries, "accepted")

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

    elapsed = round(time.time() - start, 3)
    primary_results = []
    for res in results:
        ci = res.get("confidence_interval") or [0.0, 0.0]
        if not isinstance(ci, (list, tuple)) or len(ci) < 2:
            ci = [0.0, 0.0]
        primary_results.append({
            "outcome": str(res.get("outcome", "Unknown")),
            "estimate": _safe_float(res.get("estimate"), 0.0),
            "standard_error": _safe_float(res.get("standard_error"), 0.0),
            "confidence_interval": [_safe_float(ci[0], 0.0), _safe_float(ci[1], 0.0)],
            "p_value": _safe_float(res.get("p_value"), 1.0),
            "n": int(res.get("n_analytic") or 0),
            "n_excluded": 0,
            "n_missing_dropped": 0,
            "n_analytic": int(res.get("n_analytic") or 0),
            "applied_exclusions": [],
            "decision_notes": res.get("decision_notes", []),
            "model_summary": str(res.get("model_summary", "")),
            "estimand": str(res.get("estimand", "")),
        })

    # Classify based on the first result for backward compatibility
    first = results[0] if results else {}
    return {
        "schema_version": "1.0",
        "run_id": workspace.parent.name,
        "validation_status": "accepted",
        "primary_results": primary_results,
        "conclusion_classification": _classify(
            first.get("p_value"), first.get("estimate"), first.get("standard_error")
        ),
        "execution_time_seconds": elapsed,
        "llm_calls": llm_calls,
        "llm_tokens": total_tokens,
        "llm_cost": round(total_cost, 6),
        "error": None,
    }


def _generate_code(
    config: Config,
    workspace: Path,
    plan_extraction: str,
    data_inventory: dict[str, Any],
    data_profile: str,
    data_path: Path,
    archetype_id: str,
    model: str,
) -> tuple[str, dict[str, Any]]:
    api_key = __import__("os").environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise OSError("OPENROUTER_API_KEY is not set.")

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )

    prompt = code_generation_prompt(
        plan_extraction=plan_extraction,
        data_inventory=data_inventory,
        data_profile=data_profile,
        data_path=str(data_path),
        archetype_id=archetype_id,
    )

    response = client.chat.completions.create(
        model=model,
        temperature=config.llm.temperature,
        max_tokens=config.llm.max_tokens,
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
    if content.startswith("```"):
        content = "\n".join(content.splitlines()[1:])
    if content.endswith("```"):
        content = "\n".join(content.splitlines()[:-1])
    code_str = content.strip()

    if not code_str:
        raise ValueError("LLM returned empty code.")

    return code_str, usage


def _debug_fix(
    config: Config,
    workspace: Path,
    plan_extraction: str,
    data_inventory: dict[str, Any],
    data_profile: str,
    data_path: Path,
    failed_code: str,
    error_message: str,
    archetype_id: str,
    model: str,
    simplify: bool = False,
) -> tuple[str, dict[str, Any]]:
    api_key = __import__("os").environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise OSError("OPENROUTER_API_KEY is not set.")

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )

    prompt = debug_fix_prompt(
        plan_extraction=plan_extraction,
        data_inventory=data_inventory,
        data_profile=data_profile,
        data_path=str(data_path),
        failed_code=failed_code,
        error_message=error_message,
        archetype_id=archetype_id,
        simplify=simplify,
    )

    response = client.chat.completions.create(
        model=model,
        temperature=config.llm.temperature,
        max_tokens=config.llm.max_tokens,
        messages=[
            {"role": "system", "content": "You are a research methods assistant. Fix the code and return only the corrected Python script."},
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
    if content.startswith("```"):
        content = "\n".join(content.splitlines()[1:])
    if content.endswith("```"):
        content = "\n".join(content.splitlines()[:-1])
    code_str = content.strip()

    return code_str, usage


def _execute_code(
    code_str: str,
    data_path: Path,
    workspace: Path,
    timeout: int,
) -> tuple[dict[str, Any] | None, str | None]:
    try:
        result = subprocess.run(
            [sys.executable, "-c", code_str],
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=str(workspace),
            env={
                k: v for k, v in __import__("os").environ.items()
                if k in {"PATH", "HOME", "VIRTUAL_ENV"}
            },
            check=False,
        )
    except subprocess.TimeoutExpired:
        (workspace / "output" / "generated_code.py").write_text(code_str, encoding="utf-8")
        return None, "Code execution timed out."
    except Exception as exc:  # noqa: BLE001
        (workspace / "output" / "generated_code.py").write_text(code_str, encoding="utf-8")
        return None, f"Code execution failed: {exc}"

    (workspace / "output" / "generated_code.py").write_text(code_str, encoding="utf-8")
    (workspace / "output" / "stdout.txt").write_text(result.stdout, encoding="utf-8")
    (workspace / "output" / "stderr.txt").write_text(result.stderr, encoding="utf-8")

    if result.returncode != 0:
        return None, f"Code execution failed: {result.stderr[:500]}"

    stdout = result.stdout.strip()
    if not stdout:
        return None, "Code execution produced no output."

    try:
        results = json.loads(stdout)
    except json.JSONDecodeError:
        return None, f"Code execution produced invalid JSON: {stdout[:200]}"

    # Normalize single result object to list
    if isinstance(results, dict):
        results = [results]
    if not isinstance(results, list) or not results:
        return None, "Code execution produced empty or invalid result array."

    return results, None



def _get_valid_columns(data_inventory: dict[str, Any]) -> set[str]:
    """Extract valid column names from data inventory."""
    columns = set()
    for file_info in data_inventory.get("files", []):
        for col in file_info.get("columns", []):
            col_name = col.get("name")
            if col_name:
                columns.add(col_name)
    return columns


def _sanity_check_results(results: list[dict[str, Any]]) -> dict[str, bool]:
    if not results:
        return {"passed": False, "reason": "Empty results"}

    required = ["estimate", "standard_error", "p_value", "n_analytic", "confidence_interval"]
    for i, res in enumerate(results):
        if not isinstance(res, dict):
            return {"passed": False, "reason": f"Result {i} is not an object"}
        for field in required:
            val = res.get(field)
            if val is None:
                return {"passed": False, "reason": f"Result {i}: missing or null {field}"}
            if field == "confidence_interval":
                if not isinstance(val, (list, tuple)) or len(val) < 2:
                    return {"passed": False, "reason": f"Result {i}: invalid confidence_interval"}
                continue
            if field == "n_analytic":
                try:
                    n = int(val)
                    if n <= 0:
                        return {"passed": False, "reason": f"Result {i}: n_analytic must be positive, got {n}"}
                except (TypeError, ValueError):
                    return {"passed": False, "reason": f"Result {i}: n_analytic is not an integer: {val}"}
                continue
            try:
                fval = float(val)
                if math.isnan(fval) or math.isfinite(fval) is False:
                    return {"passed": False, "reason": f"Result {i}: {field} is NaN or Inf"}
            except (TypeError, ValueError):
                return {"passed": False, "reason": f"Result {i}: {field} is not numeric: {val}"}

    return {"passed": True, "reason": ""}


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


def _error_result(workspace: Path, message: str, start: float) -> dict[str, Any]:
    run_id = workspace.parent.name
    return {
        "schema_version": "1.0",
        "run_id": run_id,
        "validation_status": "failed_execution",
        "primary_results": [],
        "conclusion_classification": "null",
        "execution_time_seconds": round(time.time() - start, 3),
        "llm_calls": 0,
        "llm_tokens": 0,
        "llm_cost": 0.0,
        "error": message,
    }


def _make_error_result(
    workspace: Path,
    message: str,
    start: float,
    llm_calls: int,
    total_tokens: int,
    total_cost: float,
    model: str,
    archetype_id: str,
    debug_retries: int,
    status: str,
) -> dict[str, Any]:
    run_id = workspace.parent.name
    return {
        "schema_version": "1.0",
        "run_id": run_id,
        "validation_status": status,
        "primary_results": [],
        "conclusion_classification": "null",
        "execution_time_seconds": round(time.time() - start, 3),
        "llm_calls": llm_calls,
        "llm_tokens": total_tokens,
        "llm_cost": round(total_cost, 6),
        "error": message,
    }


def _write_artifacts(
    workspace: Path,
    code: str,
    results_json: str,
    error: str,
    start: float,
    llm_calls: int,
    total_tokens: int,
    total_cost: float,
    model: str,
    archetype_id: str,
    debug_retries: int,
    status: str,
) -> None:
    output_dir = workspace / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Write generated code (already written during generation, but ensure it's there)
    (output_dir / "generated_code.py").write_text(code, encoding="utf-8")

    # Write results or error
    if status == "accepted" and results_json:
        (output_dir / "results.json").write_text(results_json, encoding="utf-8")
    else:
        error_result = {
            "schema_version": "1.0",
            "validation_status": status,
            "error": error,
            "execution_time_seconds": round(time.time() - start, 3),
            "llm_calls": llm_calls,
            "llm_tokens": total_tokens,
            "llm_cost": round(total_cost, 6),
        }
        (output_dir / "results.json").write_text(json.dumps(error_result, indent=2), encoding="utf-8")

    # Write audit log
    audit = {
        "schema_version": "1.0",
        "run_id": workspace.parent.name,
        "archetype": archetype_id,
        "model": model,
        "temperature": 0.7,
        "prompt_version": "v1.0",
        "plan_hash": "",
        "raw_data_manifest_hash": "",
        "files_accessed": [],
        "files_written": ["work/analysis.py", "work/DECISIONS.md", "output/results.json"],
        "validation_status": status,
        "validation_warnings": [],
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "llm_usage": {
            "total_tokens": total_tokens,
            "cost": round(total_cost, 6),
            "cost_currency": "USD",
            "model": model,
        },
        "debug_retries": debug_retries,
        "llm_calls": llm_calls,
    }
    (output_dir / "audit_log.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
