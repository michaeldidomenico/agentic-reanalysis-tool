"""Execute per-run agent loop: generate code, security scan, sample, conformance, full run."""
from __future__ import annotations

import ast
import json
import math
import re
import subprocess
import sys
import time
from io import StringIO
from pathlib import Path
from typing import Any

import pandas as pd
from openai import OpenAI

from reanalysis_tool.config import Config
from reanalysis_tool.conformance import check_conformance
from reanalysis_tool.data_inventory import compact_schema_summary
from reanalysis_tool.data_profiler import profile_data
from reanalysis_tool.parquet_converter import convert_raw_dir
from reanalysis_tool.prompts import (
    code_generation_prompt,
    code_generation_prompt_with_spec,
    debug_fix_prompt,
    debug_fix_prompt_with_spec,
)
from reanalysis_tool.result_validator import (
    AuditFinding,
    audit_spec_vs_code,
    validate_run_output,
)
from reanalysis_tool.sample_data import create_sample_data
from reanalysis_tool.security_scanner import scan as security_scan
from reanalysis_tool.semantic_checker import semantic_check
from reanalysis_tool.spec_generator import (
    AnalysisSpec,
    extract_analysis_spec,
    load_spec,
    save_spec,
)


SEMANTIC_CHECK_MAX_ITERATIONS = 12
"""Maximum number of local debug rounds in the semantic-check stage (cost-free)."""


def _extract_defined_names(code: str) -> set[str]:
    """Extract variable and DataFrame column names defined in the generated code."""
    defined: set[str] = set()

    for m in re.finditer(r"\['([^']+)'\]\s*=", code):
        defined.add(m.group(1))
    for m in re.finditer(r'\["([^"]+)"\]\s*=', code):
        defined.add(m.group(1))
    for m in re.finditer(r"rename\(\s*columns\s*=\s*\{[^}]*['\"]([^'\"]+)['\"]", code):
        defined.add(m.group(1))
    for m in re.finditer(r"\.assign\(\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*=", code):
        defined.add(m.group(1))
    for m in re.finditer(r"\.columns\s*=\s*\[[^\]]*'([^']+)'", code):
        defined.add(m.group(1))
    for m in re.finditer(r'\.columns\s*=\s*\[[^\]]*"([^"]+)"', code):
        defined.add(m.group(1))

    try:
        tree = ast.parse(code)
    except SyntaxError:
        return defined

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    defined.add(target.id)
                elif isinstance(target, ast.Subscript):
                    if isinstance(target.slice, ast.Constant) and isinstance(target.slice.value, str):
                        defined.add(target.slice.value)
                    elif isinstance(target.slice, getattr(ast, "Index", None)) and isinstance(getattr(target.slice, 'value', None), ast.Constant):
                        defined.add(target.slice.value.value)
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name):
                defined.add(node.target.id)
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            defined.add(node.name)
        elif isinstance(node, (ast.ImportFrom, ast.Import)):
            for alias in node.names:
                defined.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Attribute) and func.attr == "rename":
                for kw in node.keywords:
                    if kw.arg == "columns" and isinstance(kw.value, ast.Dict):
                        for val in kw.value.values:
                            if isinstance(val, ast.Constant) and isinstance(val.value, str):
                                defined.add(val.value)
            elif isinstance(func, ast.Attribute) and func.attr == "assign":
                for kw in node.keywords:
                    if kw.arg:
                        defined.add(kw.arg)

    return defined


def _strip_json_output(code_text: str) -> str:
    """Remove the JSON result block from generated code so outcome names
    appearing only in the result dict don't self-validate."""
    lines = code_text.splitlines()
    stripped = []
    skip_json_literal = False
    for line in lines:
        stripped_line = line.strip()
        if stripped_line.startswith(("results = [", "result = {")):
            next_idx = None
            for i, l in enumerate(lines):
                if l.strip():
                    next_idx = i
                    break
            if next_idx is not None and lines[next_idx].strip().startswith("{"):
                skip_json_literal = True
        if skip_json_literal:
            if stripped_line == "]":
                skip_json_literal = False
            continue
        if stripped_line.startswith("print(json.dumps("):
            continue
        stripped.append(line)
    return "\n".join(stripped)


def _safe_float(val: Any, default: float) -> float:
    if val is None:
        return default
    try:
        fval = float(val)
        if math.isnan(fval) or math.isfinite(fval) is False:
            return default
        return round(fval, 6)
    except (TypeError, ValueError):
        return default


def execute_run(
    config: Config,
    workspace: Path,
    plan_extraction: str,
    data_inventory: dict[str, Any],
    archetype_id: str,
    code_model: str | None = None,
    debug_model: str | None = None,
) -> dict[str, Any]:
    """Run the per-run agent loop with sample-then-full execution and plan conformance."""
    start = time.time()
    effective_model = code_model or config.llm.code_model
    effective_debug_model = debug_model or config.llm.debug_model or effective_model
    debug_retries = config.execution.debug_retries
    timeout = config.execution.timeout_seconds
    MAX_ATTEMPTS = 5

    # Convert raw data to Parquet for efficient run-time access
    raw_dir = Path(config.input.raw_data_dir)
    cache_dir = raw_dir / ".parquet_cache"
    parquet_map = convert_raw_dir(raw_dir, cache_dir, force=False)

    # Find data file path
    data_files = [f for f in (workspace / "input").rglob("*") if f.is_file() and f.suffix.lower() in {".csv", ".tsv", ".tab", ".txt", ".xlsx", ".xls", ".parquet"}]
    if not data_files:
        return _error_result(workspace, "No data file found in workspace input.", start)

    preferred = None
    for f in data_files:
        # Only prefer parquet if it's directly in the workspace input tree,
        # not buried in a .parquet_cache subdirectory. This avoids giving
        # the LLM a path it is likely to hallucinate away from.
        if f.suffix.lower() in {".parquet", ".pq"} and ".parquet_cache" not in str(f):
            preferred = f
            break
    if preferred is None:
        f = data_files[0]
        if f.name in parquet_map:
            preferred = Path(parquet_map[f.name])
        else:
            preferred = f
    data_path = preferred

    # Create sample data for smoke testing
    sample_path = data_path.parent / f"{data_path.stem}_sample{data_path.suffix}"
    create_sample_data(data_path, sample_path, n_rows=1000)

    # Generate data profile from the preferred data path
    try:
        if data_path.suffix.lower() in {".parquet", ".pq"}:
            profile_df = pd.read_parquet(data_path)
        else:
            profile_df = pd.read_csv(data_path, low_memory=False)
        file_format = data_path.suffix.lower().lstrip(".")
    except Exception:  # noqa: BLE001 - profiling is best-effort
        profile_df = None
        file_format = "csv"

    temp_inventory = dict(data_inventory)
    if profile_df is not None:
        cols = []
        for col in profile_df.columns:
            series = profile_df[col]
            missing_rate = float(series.isna().mean())
            cols.append({
                "name": str(col),
                "type": "float" if pd.api.types.is_numeric_dtype(series) else "string",
                "missing_rate": round(missing_rate, 4),
                "unique_values": int(series.nunique()),
                "role_candidates": [],
            })
        if temp_inventory.get("files"):
            temp_inventory["files"][0]["columns"] = cols
            temp_inventory["files"][0]["format"] = file_format
            temp_inventory["files"][0]["n_rows"] = len(profile_df)
            temp_inventory["files"][0]["n_columns"] = len(profile_df.columns)

    data_profile = profile_data(config, temp_inventory)

    profile_path = workspace / "work" / "data_profile.md"
    profile_path.write_text(data_profile, encoding="utf-8")

    # Step 0: Extract canonical analysis spec (optional, best-effort).
    # Uses a compact schema summary (~500 tokens) instead of the full inventory,
    # which keeps prompt size small even with million-row datasets.
    analysis_spec: AnalysisSpec | None = None
    spec_usage: dict[str, Any] = {}
    try:
        raw_data_dir = Path(config.input.raw_data_dir)
        schema_summary = compact_schema_summary(raw_data_dir, max_rows=1000)
        analysis_spec, spec_usage = extract_analysis_spec(
            config, plan_extraction, schema_summary, data_profile="",
            plan_id="", spec_id=archetype_id,
        )
        save_spec(analysis_spec, workspace)
    except Exception:  # noqa: BLE001 - spec extraction is non-blocking
        # Reuse a previously persisted spec if one exists; otherwise continue
        # on the legacy, spec-free path.
        try:
            analysis_spec = load_spec(workspace)
        except Exception:  # noqa: BLE001 - a missing/unreadable spec is non-fatal
            analysis_spec = None
        spec_usage = {}

    # Step 1: Initial code generation
    code_str, usage = _generate_code(
        config, workspace, plan_extraction, data_inventory, data_profile,
        data_path, archetype_id, effective_model,
        analysis_spec=analysis_spec,
    )
    llm_calls = 1
    total_tokens = usage.get("total_tokens", 0)
    total_cost = usage.get("cost", 0.0)

    # Fold any spec-extraction usage into the running totals.
    if analysis_spec is not None:
        total_tokens += spec_usage.get("total_tokens", 0) or 0
        total_cost += spec_usage.get("cost", 0.0) or 0.0

    code_path = workspace / "work" / "analysis.py"
    code_path.write_text(code_str, encoding="utf-8")

    # Security scan after generation
    if config.execution.security_scan:
        sec_issues = security_scan(code_str)
        if sec_issues:
            error_msg = f"Security scan failed: {'; '.join(sec_issues)}"
            _write_artifacts(workspace, code_str, "", error_msg, start, llm_calls, total_tokens, total_cost, effective_model, archetype_id, debug_retries, "rejected")
            return _make_error_result(workspace, error_msg, start, llm_calls, total_tokens, total_cost, effective_model, archetype_id, debug_retries, "rejected")

    # Extract initial column names from inventory
    initial_columns = []
    for file_info in data_inventory.get("files", []):
        for col in file_info.get("columns", []):
            col_name = col.get("name")
            if col_name:
                initial_columns.append(col_name)

    # Main loop: up to MAX_ATTEMPTS attempts to get sample-pass + conformance + full-pass
    last_error = "No attempt made."
    results = None
    validation_error = None
    final_code = code_str

    for attempt in range(MAX_ATTEMPTS):
        # Stage A: execute on sample data
        sample_code = code_str.replace(str(data_path), str(sample_path))
        _sample_results, sample_error = _execute_code(sample_code, sample_path, workspace, timeout)
        if sample_error:
            last_error = f"Sample execution failed: {sample_error}"
            if attempt < MAX_ATTEMPTS - 1:
                fix_code, fix_usage = _debug_fix(
                    config, workspace, plan_extraction, data_inventory, data_profile,
                    data_path, code_str, last_error, archetype_id, effective_debug_model,
                    simplify=False, analysis_spec=analysis_spec,
                )
                llm_calls += 1
                total_tokens += fix_usage.get("total_tokens", 0)
                total_cost += fix_usage.get("cost", 0.0)
                code_str = fix_code
                code_path.write_text(code_str, encoding="utf-8")
                if config.execution.security_scan:
                    sec_issues = security_scan(code_str)
                    if sec_issues:
                        last_error = f"Security scan failed after sample debug: {'; '.join(sec_issues)}"
                        break
                continue
            else:
                break

        # ──────────────────────────────────────────────────────────────
        # Stage A½: Semantic check (local, cost-free, up to N iterations)
        # Executes the data-preparation portion of the code and validates
        # that intermediate dataframes are non-empty, have variance, and
        # contain all required columns before any model fitting occurs.
        # ──────────────────────────────────────────────────────────────
        semantic_errors: list[dict[str, Any]] = semantic_check(
            code_str, sample_path, min_n=10, timeout=timeout,
        )
        critical_semantic = [f for f in semantic_errors if f["severity"] == "critical"]
        if critical_semantic:
            feedback_parts = [f["message"] for f in critical_semantic]
            detail_parts = [f.get("detail", "") for f in critical_semantic if f.get("detail")]
            last_error = "Semantic validation failed:\n" + "\n".join(feedback_parts)
            if detail_parts:
                last_error += "\nDetails: " + "\n".join(detail_parts)

            # Local retry loop — up to SEMANTIC_CHECK_MAX_ITERATIONS, each iteration
            # costs zero API credits (purely deterministic inspection + debug-fix LLM call).
            semantic_iter = 0
            while critical_semantic and semantic_iter < SEMANTIC_CHECK_MAX_ITERATIONS:
                fix_code, fix_usage = _debug_fix(
                    config, workspace, plan_extraction, data_inventory, data_profile,
                    data_path, code_str, last_error, archetype_id, effective_debug_model,
                    simplify=(semantic_iter >= 6),  # allow simplification after half the budget
                    analysis_spec=analysis_spec,
                )
                llm_calls += 1
                total_tokens += fix_usage.get("total_tokens", 0)
                total_cost += fix_usage.get("cost", 0.0)
                code_str = fix_code
                code_path.write_text(code_str, encoding="utf-8")

                if config.execution.security_scan:
                    sec_issues = security_scan(code_str)
                    if sec_issues:
                        last_error = f"Security scan failed after semantic debug: {'; '.join(sec_issues)}"
                        break

                semantic_iter += 1
                semantic_errors = semantic_check(
                    code_str, sample_path, min_n=10, timeout=timeout,
                )
                critical_semantic = [f for f in semantic_errors if f["severity"] == "critical"]
                if critical_semantic:
                    feedback_parts = [f["message"] for f in critical_semantic]
                    detail_parts = [f.get("detail", "") for f in critical_semantic if f.get("detail")]
                    last_error = "Semantic validation failed:\n" + "\n".join(feedback_parts)
                    if detail_parts:
                        last_error += "\nDetails: " + "\n".join(detail_parts)

            if critical_semantic:
                # Exhausted semantic retries without resolving all critical findings
                break

        # Stage B: conformance check against analysis plan
        conforms, conformance_feedback = check_conformance(
            config, workspace, plan_extraction, data_inventory, data_profile,
            str(data_path), code_str, archetype_id, effective_model,
        )
        if not conforms:
            last_error = f"Plan conformance check failed: {conformance_feedback}"
            if attempt < MAX_ATTEMPTS - 1:
                fix_code, fix_usage = _debug_fix(
                    config, workspace, plan_extraction, data_inventory, data_profile,
                    data_path, code_str, last_error, archetype_id, effective_debug_model,
                    simplify=False, analysis_spec=analysis_spec,
                )
                llm_calls += 1
                total_tokens += fix_usage.get("total_tokens", 0)
                total_cost += fix_usage.get("cost", 0.0)
                code_str = fix_code
                code_path.write_text(code_str, encoding="utf-8")
                if config.execution.security_scan:
                    sec_issues = security_scan(code_str)
                    if sec_issues:
                        last_error = f"Security scan failed after conformance debug: {'; '.join(sec_issues)}"
                        break
                continue
            else:
                break

        # Stage B½: Spec-audit (only if spec was extracted)
        if analysis_spec is not None:
            spec_dict = analysis_spec.model_dump()
            audit_findings: list[AuditFinding] = audit_spec_vs_code(spec_dict, code_str)
            critical_findings = [f for f in audit_findings if f.severity == "critical"]
            warning_findings = [f for f in audit_findings if f.severity == "warning"]
            if critical_findings:
                last_error = (
                    "Spec-audit found critical discrepancies: "
                    + "; ".join(f.message for f in critical_findings)
                )
                if attempt < MAX_ATTEMPTS - 1:
                    fix_code, fix_usage = _debug_fix(
                        config, workspace, plan_extraction, data_inventory, data_profile,
                        data_path, code_str, last_error, archetype_id, effective_debug_model,
                        simplify=False, analysis_spec=analysis_spec,
                    )
                    llm_calls += 1
                    total_tokens += fix_usage.get("total_tokens", 0)
                    total_cost += fix_usage.get("cost", 0.0)
                    code_str = fix_code
                    code_path.write_text(code_str, encoding="utf-8")
                    if config.execution.security_scan:
                        sec_issues = security_scan(code_str)
                        if sec_issues:
                            last_error = f"Security scan failed after spec-audit: {'; '.join(sec_issues)}"
                            break
                    continue
                else:
                    break
            elif warning_findings:
                # Warnings do not fail the run; feed them into one more debug
                # round so the code moves closer to the canonical spec.
                feedback = "; ".join(f.message for f in warning_findings)
                fix_code, fix_usage = _debug_fix(
                    config, workspace, plan_extraction, data_inventory, data_profile,
                    data_path, code_str, f"Code review notes: {feedback}", archetype_id,
                    effective_debug_model, simplify=False, analysis_spec=analysis_spec,
                )
                llm_calls += 1
                total_tokens += fix_usage.get("total_tokens", 0)
                total_cost += fix_usage.get("cost", 0.0)
                code_str = fix_code
                code_path.write_text(code_str, encoding="utf-8")
                if config.execution.security_scan:
                    sec_issues = security_scan(code_str)
                    if sec_issues:
                        last_error = f"Security scan failed after spec-audit: {'; '.join(sec_issues)}"
                        break

        # Stage C: execute on full data
        results, error = _execute_code(code_str, data_path, workspace, timeout)
        if error:
            last_error = error
            if attempt < MAX_ATTEMPTS - 1:
                fix_code, fix_usage = _debug_fix(
                    config, workspace, plan_extraction, data_inventory, data_profile,
                    data_path, code_str, last_error, archetype_id, effective_debug_model,
                    simplify=False, analysis_spec=analysis_spec,
                )
                llm_calls += 1
                total_tokens += fix_usage.get("total_tokens", 0)
                total_cost += fix_usage.get("cost", 0.0)
                code_str = fix_code
                code_path.write_text(code_str, encoding="utf-8")
                if config.execution.security_scan:
                    sec_issues = security_scan(code_str)
                    if sec_issues:
                        last_error = f"Security scan failed after full-data debug: {'; '.join(sec_issues)}"
                        results = None
                        break
                continue
            else:
                break

        # Stage D: validate results
        validation_error = None
        sanity = _sanity_check_results(results)
        if not sanity["passed"]:
            validation_error = f"Post-execution sanity check failed: {sanity['reason']}"
        else:
            code_text = code_str or ""
            analysis_code = _strip_json_output(code_text)
            defined_names = _extract_defined_names(code_text)
            decisions_text = ""
            decisions_path = workspace / "work" / "DECISIONS.md"
            if decisions_path.exists():
                decisions_text = decisions_path.read_text(encoding="utf-8")
            context = analysis_code + "\n" + decisions_text + "\n" + "\n".join(sorted(defined_names))
            ungrounded_outcomes = []
            for res in results:
                outcome = res.get("outcome")
                if outcome and outcome not in context:
                    ungrounded_outcomes.append(outcome)
            if ungrounded_outcomes:
                validation_error = (
                    f"Ungrounded outcome name(s): {', '.join(ungrounded_outcomes)}. "
                    "Outcome names must appear in the analysis code or DECISIONS.md."
                )

        # Stage D½: schema-validate results against ResultRecord (spec-driven runs only)
        if validation_error is None and analysis_spec is not None:
            _, schema_error = validate_run_output(results)
            if schema_error:
                validation_error = f"Result schema validation failed: {schema_error}"

        if validation_error:
            last_error = validation_error
            if attempt < MAX_ATTEMPTS - 1:
                fix_code, fix_usage = _debug_fix(
                    config, workspace, plan_extraction, data_inventory, data_profile,
                    data_path, code_str, last_error, archetype_id, effective_debug_model,
                    simplify=False, analysis_spec=analysis_spec,
                )
                llm_calls += 1
                total_tokens += fix_usage.get("total_tokens", 0)
                total_cost += fix_usage.get("cost", 0.0)
                code_str = fix_code
                code_path.write_text(code_str, encoding="utf-8")
                if config.execution.security_scan:
                    sec_issues = security_scan(code_str)
                    if sec_issues:
                        last_error = f"Security scan failed after validation debug: {'; '.join(sec_issues)}"
                        results = None
                        break
                continue
            else:
                break

        # Success: sample passed, conformance passed, semantic check passed, full run passed, validation passed
        final_code = code_str
        break

    # Finalize
    if results is not None and validation_error is None:
        all_decision_notes = []
        for res in results:
            all_decision_notes.extend(res.get("decision_notes", []))
        decisions_md = "\n".join(all_decision_notes) if all_decision_notes else ""
        (workspace / "work" / "DECISIONS.md").write_text(decisions_md, encoding="utf-8")

        _write_artifacts(workspace, final_code, json.dumps(results, indent=2), "", start, llm_calls, total_tokens, total_cost, effective_model, archetype_id, debug_retries, "accepted")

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
                "standardized_effect": res.get("standardized_effect"),
            })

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

    # Failed after all attempts
    error_msg = last_error or "Unknown error after max attempts"
    _write_artifacts(workspace, final_code, "", error_msg, start, llm_calls, total_tokens, total_cost, effective_model, archetype_id, debug_retries, "failed_execution")
    return _make_error_result(workspace, error_msg, start, llm_calls, total_tokens, total_cost, effective_model, archetype_id, debug_retries, "failed_execution")


def _generate_code(
    config: Config,
    workspace: Path,
    plan_extraction: str,
    data_inventory: dict[str, Any],
    data_profile: str,
    data_path: Path,
    archetype_id: str,
    model: str,
    analysis_spec: AnalysisSpec | None = None,
) -> tuple[str, dict[str, Any]]:
    api_key = __import__("os").environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise OSError("OPENROUTER_API_KEY is not set.")

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )

    if analysis_spec is not None:
        prompt = code_generation_prompt_with_spec(
            plan_extraction=plan_extraction,
            data_inventory=data_inventory,
            data_profile=data_profile,
            data_path=str(data_path),
            archetype_id=archetype_id,
            analysis_spec=analysis_spec.model_dump(),
        )
    else:
        prompt = code_generation_prompt(
            plan_extraction=plan_extraction,
            data_inventory=data_inventory,
            data_profile=data_profile,
            data_path=str(data_path),
            archetype_id=archetype_id,
        )

    max_tokens = config.llm.code_max_tokens or config.llm.max_tokens
    response = client.chat.completions.create(
        model=model,
        temperature=config.llm.temperature,
        max_tokens=max_tokens,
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
    analysis_spec: AnalysisSpec | None = None,
) -> tuple[str, dict[str, Any]]:
    api_key = __import__("os").environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise OSError("OPENROUTER_API_KEY is not set.")

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )

    if analysis_spec is not None:
        prompt = debug_fix_prompt_with_spec(
            plan_extraction=plan_extraction,
            data_inventory=data_inventory,
            data_profile=data_profile,
            data_path=str(data_path),
            failed_code=failed_code,
            error_message=error_message,
            archetype_id=archetype_id,
            simplify=simplify,
            analysis_spec=analysis_spec.model_dump(),
        )
    else:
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

    max_tokens = config.llm.code_max_tokens or config.llm.max_tokens
    response = client.chat.completions.create(
        model=model,
        temperature=config.llm.temperature,
        max_tokens=max_tokens,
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

    if isinstance(results, dict):
        results = [results]
    if not isinstance(results, list) or not results:
        return None, "Code execution produced empty or invalid result array."

    return results, None


def _get_valid_columns(data_inventory: dict[str, Any]) -> set[str]:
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

    (output_dir / "generated_code.py").write_text(code, encoding="utf-8")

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


def _extract_code_block(text: str) -> str:
    """Extract Python code from a markdown fenced code block."""
    lines = text.splitlines()
    in_code = False
    code_lines: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            lang = stripped[3:].strip().lower()
            if lang in ("", "python"):
                in_code = not in_code
                continue
            if in_code:
                in_code = False
                continue
        if in_code:
            code_lines.append(line)
    return "\n".join(code_lines).strip()


def _execute_cell(code: str, namespace: dict[str, Any], timeout: int) -> str:
    """Execute a single Python cell in a shared namespace."""
    old_stdout = sys.stdout
    sys.stdout = captured = StringIO()
    try:
        exec(code, namespace)  # noqa: S102 - REPL cells run locally against trusted analysis code
        return captured.getvalue()
    finally:
        sys.stdout = old_stdout


def _repl_debug_fix(
    client: OpenAI,
    config: Config,
    model: str,
    failed_code: str,
    error_message: str,
    plan_extraction: str,
    data_inventory: dict[str, Any],
    data_profile: str,
    data_path: Path,
    archetype_id: str,
    namespace: dict[str, Any],
    cell_num: int,
) -> tuple[str, dict[str, Any]]:
    """Ask the LLM to fix a single failed REPL cell."""
    api_key = __import__("os").environ.get("OPENROUTER_API_KEY")
    if not api_key:
        return "", {}

    safe_state = {k: str(v) for k, v in namespace.items() if not k.startswith("_")}
    prompt = f"""You are a research methods assistant. Fix the code and return ONLY the corrected Python code block.

## Analysis Plan
{plan_extraction}

## Data Inventory
{json.dumps(data_inventory, indent=2)}

## Data Profile
{data_profile}

## Failed Code (cell {cell_num})
```python
{failed_code}
```

## Error
{error_message}

## Current Namespace State
{json.dumps(safe_state, indent=2, default=str)}

## Rules
- Return ONLY a Python code block
- Fix the specific error
- Do NOT change the analysis design
- Do NOT use exec, eval, __import__, subprocess, os.system, socket, compile, open(), or network calls"""

    try:
        response = client.chat.completions.create(
            model=model,
            temperature=config.llm.temperature,
            max_tokens=config.llm.code_max_tokens or config.llm.max_tokens,
            messages=[
                {"role": "system", "content": "You are a research methods assistant. Return only valid Python code."},
                {"role": "user", "content": prompt},
            ],
        )
    except Exception:  # noqa: BLE001 - debug fix is best-effort
        return "", {}

    raw_usage = response.usage or {}
    if isinstance(raw_usage, dict):
        usage = {
            "prompt_tokens": raw_usage.get("prompt_tokens", 0) or 0,
            "completion_tokens": raw_usage.get("completion_tokens", 0) or 0,
            "total_tokens": raw_usage.get("total_tokens", 0) or 0,
            "cost": raw_usage.get("cost", 0.0) or 0.0,
        }
    else:
        usage = {
            "prompt_tokens": getattr(raw_usage, "prompt_tokens", 0) or 0,
            "completion_tokens": getattr(raw_usage, "completion_tokens", 0) or 0,
            "total_tokens": getattr(raw_usage, "total_tokens", 0) or 0,
            "cost": getattr(raw_usage, "cost", 0.0) or 0.0,
        }

    content = response.choices[0].message.content or ""
    code = _extract_code_block(content)
    return code, usage


def execute_repl_run(
    config: Config,
    workspace: Path,
    plan_extraction: str,
    data_inventory: dict[str, Any],
    archetype_id: str,
    code_model: str | None = None,
    debug_model: str | None = None,
) -> dict[str, Any]:
    """REPL-style incremental code execution."""
    start = time.time()
    effective_model = code_model or config.llm.code_model
    effective_debug_model = debug_model or config.llm.debug_model or effective_model
    timeout = config.execution.timeout_seconds

    raw_dir = Path(config.input.raw_data_dir)
    cache_dir = raw_dir / ".parquet_cache"
    parquet_map = convert_raw_dir(raw_dir, cache_dir, force=False)

    data_files = [f for f in (workspace / "input").rglob("*") if f.is_file() and f.suffix.lower() in {".csv", ".tsv", ".tab", ".txt", ".xlsx", ".xls", ".parquet"}]
    if not data_files:
        return _error_result(workspace, "No data file found in workspace input.", start)

    preferred = None
    for f in data_files:
        if f.suffix.lower() in {".parquet", ".pq"} and ".parquet_cache" not in str(f):
            preferred = f
            break
    if preferred is None:
        f = data_files[0]
        if f.name in parquet_map:
            preferred = Path(parquet_map[f.name])
        else:
            preferred = f
    data_path = preferred

    sample_path = data_path.parent / f"{data_path.stem}_sample{data_path.suffix}"
    create_sample_data(data_path, sample_path, n_rows=1000)

    try:
        if data_path.suffix.lower() in {".parquet", ".pq"}:
            profile_df = pd.read_parquet(data_path)
        else:
            profile_df = pd.read_csv(data_path, low_memory=False)
        file_format = data_path.suffix.lower().lstrip(".")
    except Exception:  # noqa: BLE001 - profiling is best-effort
        profile_df = None
        file_format = "csv"

    temp_inventory = dict(data_inventory)
    if profile_df is not None:
        cols = []
        for col in profile_df.columns:
            series = profile_df[col]
            missing_rate = float(series.isna().mean())
            cols.append({
                "name": str(col),
                "type": "float" if pd.api.types.is_numeric_dtype(series) else "string",
                "missing_rate": round(missing_rate, 4),
                "unique_values": int(series.nunique()),
                "role_candidates": [],
            })
        if temp_inventory.get("files"):
            temp_inventory["files"][0]["columns"] = cols
            temp_inventory["files"][0]["format"] = file_format
            temp_inventory["files"][0]["n_rows"] = len(profile_df)
            temp_inventory["files"][0]["n_columns"] = len(profile_df.columns)

    data_profile = profile_data(config, temp_inventory)
    profile_path = workspace / "work" / "data_profile.md"
    profile_path.write_text(data_profile, encoding="utf-8")

    api_key = __import__("os").environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise OSError("OPENROUTER_API_KEY is not set.")

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

    results_path = workspace / "output" / "results.json"
    output_dir = workspace / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    from reanalysis_tool.analysis_kit import (
        fit_logit,
        fit_ols,
        get_schema,
        load_data,
        write_results,
    )

    namespace: dict[str, Any] = {}
    namespace["DATA_PATH"] = str(data_path)
    namespace["SAMPLE_PATH"] = str(sample_path)
    namespace["RESULTS_PATH"] = str(results_path)
    namespace["load_data"] = load_data
    namespace["get_schema"] = get_schema
    namespace["write_results"] = write_results
    namespace["fit_ols"] = fit_ols
    namespace["fit_logit"] = fit_logit
    max_cells = 20
    llm_calls = 0
    total_tokens = 0
    total_cost = 0.0
    final_code = ""

    user_prompt = f"""## Analysis Plan
{plan_extraction}

## Data Inventory
{json.dumps(data_inventory, indent=2)}

## Data Profile
{data_profile}

## Predefined Variables
- DATA_PATH = "{data_path}"
- SAMPLE_PATH = "{sample_path}"
- RESULTS_PATH = "{results_path}"

## Task
Write the first Python code cell. Use analysis_kit to load and inspect the data from DATA_PATH."""

    for cell_num in range(1, max_cells + 1):
        system_prompt = f"""You are a research analyst. Write ONE Python code cell at a time.

Available runtime library (analysis_kit):
```python
from reanalysis_tool.analysis_kit import load_data, get_schema, write_results, fit_ols, fit_logit

# Load data
result = load_data(path)  # returns dict with 'df' and 'schema'
df = result["df"]
schema = result["schema"]

# Inspect
schema = get_schema(df)

# Write results when done
write_results(path, obj)
```

Rules:
1. Each response must contain exactly ONE Python code block
2. Do NOT include commentary outside the code block
3. Import pandas, numpy, statsmodels, etc. as needed
4. Use print() to inspect data
5. When analysis is complete, call write_results('{results_path}', results)
6. Do NOT use exec, eval, __import__, subprocess, os.system, socket, compile, open(), or network calls
7. Use label-based indexing for coefficients
"""

        response = client.chat.completions.create(
            model=effective_model,
            temperature=config.llm.temperature,
            max_tokens=config.llm.code_max_tokens or config.llm.max_tokens,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )

        llm_calls += 1
        raw_usage = response.usage or {}
        if isinstance(raw_usage, dict):
            total_tokens += raw_usage.get("total_tokens", 0) or 0
            total_cost += raw_usage.get("cost", 0.0) or 0.0
        else:
            total_tokens += getattr(raw_usage, "total_tokens", 0) or 0
            total_cost += getattr(raw_usage, "cost", 0.0) or 0.0

        content = response.choices[0].message.content or ""
        code = _extract_code_block(content)
        if not code:
            error_msg = f"LLM returned no code in cell {cell_num}"
            _write_artifacts(workspace, final_code, "", error_msg, start, llm_calls, total_tokens, total_cost, effective_model, archetype_id, config.execution.debug_retries, "failed_execution")
            return _make_error_result(workspace, error_msg, start, llm_calls, total_tokens, total_cost, effective_model, archetype_id, config.execution.debug_retries, "failed_execution")

        final_code = code

        if config.execution.security_scan:
            sec_issues = security_scan(code)
            # Syntax errors are recoverable in REPL mode; let execution catch them
            real_sec_issues = [issue for issue in sec_issues if "syntax errors" not in issue.lower()]
            if real_sec_issues:
                error_msg = f"Security scan failed in cell {cell_num}: {'; '.join(real_sec_issues)}"
                _write_artifacts(workspace, final_code, "", error_msg, start, llm_calls, total_tokens, total_cost, effective_model, archetype_id, config.execution.debug_retries, "rejected")
                return _make_error_result(workspace, error_msg, start, llm_calls, total_tokens, total_cost, effective_model, archetype_id, config.execution.debug_retries, "rejected")

        try:
            stdout = _execute_cell(code, namespace, timeout)
        except subprocess.TimeoutExpired:
            error_msg = f"Cell {cell_num} timed out"
            _write_artifacts(workspace, final_code, "", error_msg, start, llm_calls, total_tokens, total_cost, effective_model, archetype_id, config.execution.debug_retries, "failed_execution")
            return _make_error_result(workspace, error_msg, start, llm_calls, total_tokens, total_cost, effective_model, archetype_id, config.execution.debug_retries, "failed_execution")
        except Exception as e:  # noqa: BLE001 - REPL errors are handled by the debug loop
            error_msg = f"Cell {cell_num} error: {e}"
            fix_code, fix_usage = _repl_debug_fix(
                client, config, effective_debug_model, code, error_msg,
                plan_extraction, data_inventory, data_profile, data_path,
                archetype_id, namespace, cell_num
            )
            total_tokens += fix_usage.get("total_tokens", 0)
            total_cost += fix_usage.get("cost", 0.0)
            llm_calls += 1

            if not fix_code:
                _write_artifacts(workspace, final_code, "", error_msg, start, llm_calls, total_tokens, total_cost, effective_model, archetype_id, config.execution.debug_retries, "failed_execution")
                return _make_error_result(workspace, error_msg, start, llm_calls, total_tokens, total_cost, effective_model, archetype_id, config.execution.debug_retries, "failed_execution")

            final_code = fix_code
            if config.execution.security_scan:
                sec_issues = security_scan(fix_code)
                if sec_issues:
                    error_msg = f"Security scan failed after fix: {'; '.join(sec_issues)}"
                    _write_artifacts(workspace, final_code, "", error_msg, start, llm_calls, total_tokens, total_cost, effective_model, archetype_id, config.execution.debug_retries, "rejected")
                    return _make_error_result(workspace, error_msg, start, llm_calls, total_tokens, total_cost, effective_model, archetype_id, config.execution.debug_retries, "rejected")

            try:
                stdout = _execute_cell(fix_code, namespace, timeout)
            except Exception as e2:  # noqa: BLE001 - REPL errors are handled by the debug loop
                error_msg = f"Cell {cell_num} error after fix: {e2}"
                _write_artifacts(workspace, final_code, "", error_msg, start, llm_calls, total_tokens, total_cost, effective_model, archetype_id, config.execution.debug_retries, "failed_execution")
                return _make_error_result(workspace, error_msg, start, llm_calls, total_tokens, total_cost, effective_model, archetype_id, config.execution.debug_retries, "failed_execution")

        code_path = workspace / "work" / "analysis.py"
        code_path.write_text(final_code, encoding="utf-8")

        if results_path.exists():
            try:
                results = json.loads(results_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                results = {}

            elapsed = round(time.time() - start, 3)
            _write_artifacts(workspace, final_code, json.dumps(results, indent=2), "", start, llm_calls, total_tokens, total_cost, effective_model, archetype_id, config.execution.debug_retries, "accepted")

            primary_results = []
            if isinstance(results, dict):
                results = [results]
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
                    "standardized_effect": res.get("standardized_effect"),
                })

            return {
                "schema_version": "1.0",
                "run_id": workspace.parent.name,
                "validation_status": "accepted",
                "primary_results": primary_results,
                "conclusion_classification": _classify(
                    results[0].get("p_value") if results else None,
                    results[0].get("estimate") if results else None,
                    results[0].get("standard_error") if results else None,
                ),
                "execution_time_seconds": elapsed,
                "llm_calls": llm_calls,
                "llm_tokens": total_tokens,
                "llm_cost": round(total_cost, 6),
                "error": None,
            }

        user_prompt = f"""Cell {cell_num} executed successfully.
Stdout:
{stdout}

Write the next cell. When done, call write_results('{results_path}', results) with a dict containing: estimate, standard_error, p_value, n_analytic, confidence_interval, model_summary, estimand, decision_notes."""

    error_msg = f"Exhausted {max_cells} cells without calling write_results"
    _write_artifacts(workspace, final_code, "", error_msg, start, llm_calls, total_tokens, total_cost, effective_model, archetype_id, config.execution.debug_retries, "failed_execution")
    return _make_error_result(workspace, error_msg, start, llm_calls, total_tokens, total_cost, effective_model, archetype_id, config.execution.debug_retries, "failed_execution")
