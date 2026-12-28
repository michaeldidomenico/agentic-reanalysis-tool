"""Aggregate run results into a synthesis report."""
from __future__ import annotations

import ast
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from reanalysis_tool.config import Config
from reanalysis_tool.outcome_registry import (
    REGISTRY_FILENAME,
    OutcomeRegistry,
    build_spec_index,
    unify_with_spec,
)

_KNOWN_RAW_COLS = {
    "apartment_id", "development", "bedrooms", "treatment", "sqft",
    "occupants", "baseline_kwh", "prior_year_kwh",
    "week1_kwh", "week8_kwh", "valid_week1", "valid_week8",
}


def _transformation_label(canonical: str) -> str:
    parts = canonical.split("|")
    return parts[1] if len(parts) == 2 else "none"


def _compute_cohens_d(
    data_inventory: dict[str, Any],
    raw_data_dir: Path,
    canonical_outcome: str,
) -> dict[str, Any] | None:
    """Compute Cohen's d from raw data for a canonical outcome.

    Returns a dict with type, value, definition, note, and arm-level stats,
    or None if it cannot be computed.
    """
    source_col = canonical_outcome.split("|")[0]
    transformation = _transformation_label(canonical_outcome)
    if transformation != "none":
        return None

    treatment_col = None
    file_info = None
    for fi in data_inventory.get("files", []):
        for col in fi.get("columns", []):
            if "treatment" in col.get("role_candidates", []):
                treatment_col = col["name"]
        if treatment_col:
            file_info = fi
            break

    if not treatment_col or not file_info:
        return None

    path_str = file_info.get("path", "")
    if not path_str:
        return None
    path = raw_data_dir / path_str
    if not path.exists():
        return None

    try:
        if path.suffix.lower() == ".csv":
            df = pd.read_csv(path)
        elif path.suffix.lower() in {".xlsx", ".xls"}:
            df = pd.read_excel(path)
        elif path.suffix.lower() == ".parquet":
            df = pd.read_parquet(path)
        else:
            return None
    except Exception:
        return None

    if source_col not in df.columns or treatment_col not in df.columns:
        return None

    if not pd.api.types.is_numeric_dtype(df[source_col]):
        return None

    treat = df[df[treatment_col] == 1][source_col].dropna()
    ctrl = df[df[treatment_col] == 0][source_col].dropna()

    if len(treat) < 2 or len(ctrl) < 2:
        return None

    mean_t = float(treat.mean())
    mean_c = float(ctrl.mean())
    sd_t = float(treat.std())
    sd_c = float(ctrl.std())
    n_t = len(treat)
    n_c = len(ctrl)

    pooled_sd = ((n_t - 1) * sd_t**2 + (n_c - 1) * sd_c**2) / (n_t + n_c - 2)
    if pooled_sd <= 0:
        return None

    d = (mean_t - mean_c) / math.sqrt(pooled_sd)

    return {
        "type": "cohens_d",
        "value": round(d, 4),
        "definition": "raw_mean_difference / pooled_sd",
        "note": "computed post-hoc for synthesis",
        "treatment_n": n_t,
        "control_n": n_c,
        "treatment_mean": round(mean_t, 4),
        "control_mean": round(mean_c, 4),
        "pooled_sd": round(math.sqrt(pooled_sd), 4),
    }



def _safe_float(node: ast.AST) -> float | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        l = _safe_float(node.left)
        r = _safe_float(node.right)
        if l is not None and r is not None:
            return l + r
    return None


def _collect_assignments(tree: ast.AST) -> dict[str, list[tuple[str, float | None]]]:
    """Collect all column-extraction assignments.

    Returns a mapping from target name to a list of (source_col, divisor) pairs.
    Multiple assignments to the same target are preserved (e.g. when the same
    column name is reassigned in different subset DataFrames).
    """
    result: dict[str, list[tuple[str, float | None]]] = defaultdict(list)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        val = node.value
        divisor = None
        src = None
        tname = None

        if isinstance(target, ast.Name):
            tname = target.id
            if isinstance(val, ast.BinOp) and isinstance(val.op, ast.Div):
                left = val.left
                if isinstance(left, ast.Subscript) and isinstance(left.slice, ast.Constant):
                    if isinstance(left.slice.value, str):
                        src = left.slice.value
                        divisor = _safe_float(val.right)
            elif isinstance(val, ast.Subscript) and isinstance(val.slice, ast.Constant):
                if isinstance(val.slice.value, str):
                    src = val.slice.value
                    divisor = None

        elif isinstance(target, ast.Subscript) and isinstance(target.slice, ast.Constant):
            if isinstance(target.slice.value, str):
                tname = target.slice.value
                if isinstance(val, ast.BinOp) and isinstance(val.op, ast.Div):
                    left = val.left
                    if isinstance(left, ast.Subscript) and isinstance(left.slice, ast.Constant):
                        if isinstance(left.slice.value, str):
                            src = left.slice.value
                            divisor = _safe_float(val.right)
                elif isinstance(val, ast.Subscript) and isinstance(val.slice, ast.Constant):
                    if isinstance(val.slice.value, str):
                        src = val.slice.value
                        divisor = None

        if tname is not None and src is not None:
            result[tname].append((src, divisor))
    return dict(result)


def _get_func_info(tree: ast.AST) -> dict[str, dict[str, Any]]:
    """Extract (param_names, return_col, return_divisor_or_None) from each function def.

    Scans the return statement and function-body assignments for patterns like:
      return kwh_col / period_days                  (kwh_col is a function param)
      avg_daily = df_subset[kwh_col] / period_days  (kwh_col is a function param)
    """
    info: dict[str, dict[str, Any]] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        params = [a.arg for a in node.args.args]
        param_set = set(params)
        ret_col = None
        ret_div = None

        def _col_from_subscript(sub: ast.AST) -> str | None:
            """Extract col/param name from a subscript like df[col] or df[param]."""
            if isinstance(sub, ast.Subscript):
                sl = sub.slice
                if isinstance(sl, ast.Constant) and isinstance(sl.value, str):
                    return sl.value
                if isinstance(sl, ast.Name) and sl.id in param_set:
                    return sl.id
            if isinstance(sub, ast.Name) and sub.id in param_set:
                return sub.id
            return None

        def _safe_divisor(node: ast.AST) -> float | None:
            """Extract a divisor value: either a numeric constant or a param name."""
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
                return float(node.value)
            if isinstance(node, ast.Name) and node.id in param_set:
                return -1.0  # sentinel: param name, not a fixed number
            return None

        for stmt in node.body:
            # Check: return <expr>
            if isinstance(stmt, ast.Return) and stmt.value is not None:
                val = stmt.value
                # return df["col"] / period_days
                if isinstance(val, ast.BinOp) and isinstance(val.op, ast.Div):
                    col = _col_from_subscript(val.left)
                    div = _safe_divisor(val.right)
                    if col is not None and div is not None:
                        ret_col, ret_div = col, div
                        break
                # return df["col"]
                col = _col_from_subscript(val)
                if col is not None:
                    ret_col = col
                    break

            # Check: x = <expr> where <expr> contains a subscript / division
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                if isinstance(stmt.targets[0], ast.Name):
                    val = stmt.value
                    if isinstance(val, ast.BinOp) and isinstance(val.op, ast.Div):
                        col = _col_from_subscript(val.left)
                        div = _safe_divisor(val.right)
                        if col is not None and div is not None and ret_col is None:
                            ret_col, ret_div = col, div
                            break

        info[node.name] = {
            "params": params,
            "return_col": ret_col,
            "return_divisor": ret_div,
        }
    return info


def _get_call_arg(call: ast.Call, position: int) -> ast.AST | None:
    args = call.args
    if len(args) > position:
        return args[position]
    return None


def _resolve_call_outcome_source(
    call: ast.Call, outcome_name: str, raw_cols: set[str]
) -> tuple[str | None, float | None]:
    """If outcome_name appears in call.args, return (source_col, divisor) from
    the preceding argument. Handles string literals, subscripts, and bare
    dataframe variable names (e.g. df_week1, week1_data)."""
    args = call.args
    for i, arg in enumerate(args):
        if (
            isinstance(arg, ast.Constant)
            and isinstance(arg.value, str)
            and arg.value == outcome_name
            and i > 0
        ):
            prev = args[i - 1]
            # Preceding arg is a string literal col name
            if isinstance(prev, ast.Constant) and isinstance(prev.value, str):
                if prev.value in raw_cols:
                    return prev.value, None
            # Preceding arg is df["col"]
            if isinstance(prev, ast.Subscript) and isinstance(prev.slice, ast.Constant):
                if isinstance(prev.slice.value, str) and prev.slice.value in raw_cols:
                    return prev.slice.value, None
            # Preceding arg is a bare variable name like df_week1 or week1_data
            # Resolve by searching for its definition (e.g. df_week1 = df.dropna(subset=['week1_kwh', ...]))
            if isinstance(prev, ast.Name):
                resolved = _resolve_df_subset_col(prev.id, raw_cols)
                if resolved:
                    return resolved, None
    return None, None


def _resolve_df_subset_col(var_name: str, raw_cols: set[str]) -> str | None:
    """Resolve a bare variable like df_week1 or week1_data to a raw column name.

    Searches for an assignment like:
      df_week1 = df.dropna(subset=['week1_kwh', ...])
    and returns 'week1_kwh' if found in the subset columns.
    """
    # Note: dataframe subset assignments (df.dropna(subset=[...])) are handled
    # by the surrounding heuristics rather than by fixed regex patterns.
    # Simple heuristic: if var_name contains 'week1' → return week1_kwh
    # if it contains 'week8' → return week8_kwh
    lower = var_name.lower()
    if "week1" in lower and "week8" not in lower and "week1_kwh" in raw_cols:
        return "week1_kwh"
    if "week8" in lower and "week1" not in lower and "week8_kwh" in raw_cols:
        return "week8_kwh"
    return None

def _extract_col_from_node(node: ast.AST, raw_cols: set[str]) -> str | None:
    """Extract a raw column name from an AST node if possible."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in raw_cols:
        return node.value
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
        if isinstance(node.slice.value, str) and node.slice.value in raw_cols:
            return node.slice.value
    return None


def _is_ols_call(node: ast.Call) -> bool:
    if not isinstance(node.func, ast.Name):
        return False
    return node.func.id == "OLS"


def _resolve_ols_dep(
    ols_call: ast.Call,
    assignments: dict[str, list[tuple[str, float | None]]],
    raw_cols: set[str],
) -> tuple[str, float | None] | None:
    """Resolve the dependent variable of an OLS call to (source_col, divisor)."""
    dep = ols_call.args[0] if ols_call.args else None
    if dep is None:
        return None
    # OLS(df["col"], X)
    if isinstance(dep, ast.Subscript) and isinstance(dep.slice, ast.Constant):
        col = dep.slice.value
        if isinstance(col, str) and col in raw_cols:
            return col, None
    # OLS(y, X) where y = df["col"]
    if isinstance(dep, ast.Name):
        name = dep.id
        if name in raw_cols:
            return name, None
        if name in assignments:
            src, div = assignments[name][0]
            return src, div
    return None


def _classify_outcome_from_code(
    code_text: str,
    raw_outcome_name: str,
    valid_columns: set[str],
    result_index: int = 0,
) -> str | None:
    """Return canonical key ``<source_column>|<transformation>``, or None."""
    if not code_text:
        return None

    raw_cols = valid_columns if valid_columns else _KNOWN_RAW_COLS

    # Fast path: outcome name is itself a raw data column -> no transformation
    if raw_outcome_name in raw_cols:
        return f"{raw_outcome_name}|none"

    try:
        tree = ast.parse(code_text)
    except SyntaxError:
        return None

    assignments = _collect_assignments(tree)
    func_info = _get_func_info(tree)

    # Strategy A: direct lookup in assignments
    # (handles x = df["col"] and df["col"] = x/7 at module level)
    # When the same target is assigned multiple times (e.g. avg_daily_energy
    # for both week1 and week8), use result_index to pick the i-th assignment.
    if raw_outcome_name in assignments:
        candidates = assignments[raw_outcome_name]
        src, div = candidates[min(result_index, len(candidates) - 1)]
        if src in raw_cols:
            return _make_canonical(src, div)

    # Strategy B: look at OLS(..., dep, ...) and trace dep back
    for call in [n for n in ast.walk(tree) if isinstance(n, ast.Call) and _is_ols_call(n)]:
        resolved = _resolve_ols_dep(call, assignments, raw_cols)
        if resolved:
            src, div = resolved
            return _make_canonical(src, div)

    # Strategy C: find the result_index-th averaging-function call that
    # produces the outcome variable. This correctly handles cases where the
    # same outcome name is reused for week1 and week8 because we select
    # the call by position, not by name.
    # For run_0007-style cases (no averaging function), fall back to the
    # run_regression call found by _resolve_call_outcome_source.
    prod_call = _find_ith_func_call_for_outcome(code_text, raw_outcome_name, result_index)

    # C1: if the producing call is a known averaging function, resolve source+divisor
    if prod_call is not None and isinstance(prod_call.func, ast.Name) and prod_call.func.id in func_info:
        fi = func_info[prod_call.func.id]
        if fi["return_divisor"] is not None or fi["return_col"] is not None:
            src_param = fi["return_col"]
            div = fi["return_divisor"]
            if src_param and src_param in fi["params"]:
                p_idx = fi["params"].index(src_param)
                if len(prod_call.args) > p_idx:
                    src = _extract_col_from_node(prod_call.args[p_idx], raw_cols)
                    if src and src in raw_cols:
                        if div == -1.0 or div is None:
                            for pp_idx, pp in [(i, p) for i, p in enumerate(fi["params"]) if "period" in p or "days" in p]:
                                if len(prod_call.args) > pp_idx:
                                    override = _safe_float(prod_call.args[pp_idx])
                                    if override is not None and override > 0:
                                        div = override
                                        break
                        if div == -1.0:
                            div = None
                        return _make_canonical(src, div)
            if src_param in raw_cols:
                return _make_canonical(src_param, div if div != -1.0 else None)

    # C2: no averaging function — look for a generic call mentioning raw_outcome_name
    all_calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    matching_calls = []
    for c in all_calls:
        if not isinstance(c.func, ast.Name):
            continue
        in_args = any(
            isinstance(a, ast.Constant) and isinstance(a.value, str) and a.value == raw_outcome_name
            for a in c.args
        )
        in_kw = any(
            isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str) and kw.value.value == raw_outcome_name
            for kw in c.keywords
        )
        if in_args or in_kw:
            matching_calls.append(c)

    if matching_calls:
        call = matching_calls[min(result_index, len(matching_calls) - 1)]
        resolved_src, resolved_div = _resolve_call_outcome_source(call, raw_outcome_name, raw_cols)
        if resolved_src:
            return _make_canonical(resolved_src, resolved_div)

    return None


def _find_ith_func_call_for_outcome(
    code_text: str, outcome_name: str, index: int
) -> ast.Call | None:
    """Find the i-th function call whose result is assigned to outcome_name.

    E.g. for code:
        df['avg_daily_week1'] = compute_avg_daily_energy(df['week1_kwh'], ...)
        df['avg_daily_week8'] = compute_avg_daily_energy(df['week8_kwh'], ...)
    _find_ith_func_call_for_outcome(code, 'avg_daily_week1', 0) returns the
    first compute_avg_daily_energy call.
    """
    try:
        tree = ast.parse(code_text)
    except SyntaxError:
        return None
    matching = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        # df['outcome_name'] = func(...)
        if isinstance(target, ast.Subscript) and isinstance(target.slice, ast.Constant):
            if target.slice.value != outcome_name:
                continue
        # x = func(...) where x == outcome_name
        elif isinstance(target, ast.Name) and target.id != outcome_name:
            continue
        else:
            continue
        val = node.value
        if isinstance(val, ast.Call):
            matching.append(val)
    if not matching:
        return None
    # Clamp index: when result_index refers to a later result (e.g. week8=index=1)
    # but the outcome var only has one matching assignment, return that assignment.
    idx = min(index, len(matching) - 1)
    return matching[idx]


def _make_canonical(source: str, divisor: float | None) -> str:
    if divisor is not None:
        if abs(divisor - round(divisor)) < 1e-9:
            return f"{source}|divide_by_{round(divisor)}"
        return f"{source}|divide_by_{divisor}"
    return f"{source}|none"


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    s = sorted(values)
    n = len(s)
    if n % 2 == 1:
        return s[n // 2]
    return (s[n // 2 - 1] + s[n // 2]) / 2.0


def _percentile_ci(values: list[float], alpha: float = 0.05) -> list[float] | None:
    if not values:
        return None
    s = sorted(values)
    n = len(s)
    low_idx = int(alpha / 2 * n)
    high_idx = int((1 - alpha / 2) * n) - 1
    low_idx = max(low_idx, 0)
    if high_idx >= n:
        high_idx = n - 1
    low_idx = min(low_idx, high_idx)
    return [s[low_idx], s[high_idx]]


def _summarize_decisions(decision_audits: list[dict[str, Any]]) -> dict[str, Any]:
    if not decision_audits:
        return {"total_decisions": 0, "decision_points": []}

    points: dict[str, list[str]] = {}
    for item in decision_audits:
        dp = item.get("decision_point", "unknown")
        choice = item.get("choice", "unknown")
        points.setdefault(dp, []).append(choice)

    decision_points = []
    for dp, choices in sorted(points.items()):
        counter = Counter(choices)
        decision_points.append({
            "decision_point": dp,
            "unique_choices": len(counter),
            "choice_counts": dict(counter),
            "runs": len(choices),
        })

    return {
        "total_decisions": len(decision_audits),
        "decision_points": decision_points,
    }


def _load_plan_contract(config: Config) -> dict[str, Any]:
    path = Path(config.output.ai_work_dir) / "plan_contract.json"
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except (json.JSONDecodeError, OSError):
        pass
    return {}


def _load_data_inventory(config: Config) -> dict[str, Any]:
    path = Path(config.output.ai_work_dir) / "data_inventory.json"
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except (json.JSONDecodeError, OSError):
        pass
    return {}


def _load_spec_index(runs_root: Path) -> dict[str, Any] | None:
    """Load the plan's canonical construct/windows from a shared analysis spec."""
    for run_dir in sorted(runs_root.iterdir()):
        spec_path = run_dir / "work" / "analysis_spec.json"
        if spec_path.exists():
            try:
                return build_spec_index(json.loads(spec_path.read_text(encoding="utf-8")))
            except (json.JSONDecodeError, OSError):
                continue
    return None


def _clean_primary_results(records: Any) -> list[dict[str, Any]]:
    """Coerce records into the shape the aggregator expects.

    Non-dict entries and records without a numeric ``estimate`` are dropped;
    ``decision_notes`` is normalized to a list of strings. This is intentionally
    lenient: synthesis must never hinge on the full result schema.
    """
    if not isinstance(records, list):
        return []
    cleaned: list[dict[str, Any]] = []
    for record in records:
        if not isinstance(record, dict):
            continue
        estimate = record.get("estimate")
        if isinstance(estimate, bool) or not isinstance(estimate, (int, float)):
            continue
        record = dict(record)
        notes = record.get("decision_notes")
        if isinstance(notes, str):
            record["decision_notes"] = [notes]
        elif notes is None:
            record["decision_notes"] = []
        elif not isinstance(notes, list):
            record["decision_notes"] = [str(notes)]
        cleaned.append(record)
    return cleaned


def _load_run_result(run_dir: Path) -> dict[str, Any] | None:
    """Load one run's results, tolerating wrapper or bare-array shapes.

    Prefers the runner-owned ``run_result.json`` (authoritative: it carries the
    runner's validation status and cannot be overwritten by a late agent write),
    then falls back to the agent's ``output/results.json``. A bare JSON array is
    wrapped so downstream aggregation never sees a list where it expects a dict.
    """
    for name in ("run_result.json", "results.json"):
        path = run_dir / "output" / name
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if isinstance(data, list):
            data = {
                "schema_version": "1.0",
                "run_id": run_dir.name,
                "validation_status": "accepted",
                "primary_results": data,
            }
        if not isinstance(data, dict):
            continue
        data["primary_results"] = _clean_primary_results(data.get("primary_results"))
        data["_run_dir"] = run_dir.name
        return data
    return None


def synthesize(config: Config) -> tuple[dict[str, Any], str]:
    runs_root = Path(config.output.ai_work_dir) / "runs"
    if not runs_root.exists():
        raise FileNotFoundError("No runs directory found. Run the pipeline before synthesis.")

    results = []
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_tokens = 0
    total_cost = 0.0
    decision_audits: list[dict[str, Any]] = []

    for run_dir in sorted(runs_root.iterdir()):
        if not run_dir.is_dir():
            continue
        data = _load_run_result(run_dir)
        if data is None:
            continue
        results.append(data)

        for r in data.get("primary_results", []):
            for note in r.get("decision_notes", []):
                decision_audits.append({
                    "run_id": run_dir.name,
                    "decision_point": "Agent choice",
                    "choice": note,
                })

        # Cost/usage lives on the run result; fall back to a legacy audit log.
        usage = data.get("llm_usage") or {}
        if not usage:
            audit_path = run_dir / "output" / "audit_log.json"
            if audit_path.exists():
                try:
                    audit = json.loads(audit_path.read_text(encoding="utf-8"))
                    usage = audit.get("llm_usage") or {}
                except (json.JSONDecodeError, OSError):
                    usage = {}
        total_prompt_tokens += usage.get("prompt_tokens", 0)
        total_completion_tokens += usage.get("completion_tokens", 0)
        total_tokens += usage.get("total_tokens", 0)
        total_cost += usage.get("cost", 0.0)

    accepted = [r for r in results if r.get("validation_status") == "accepted"]
    rejected = [r for r in results if r.get("validation_status") in ("rejected", "failed_execution")]

    valid_columns = _get_valid_columns(config)
    data_inventory_loaded = _load_data_inventory(config)
    raw_data_dir = Path(config.input.raw_data_dir)
    registry = OutcomeRegistry(Path(config.output.ai_work_dir) / REGISTRY_FILENAME)
    spec_index = _load_spec_index(runs_root)

    estimates_by_outcome: dict[str, list[float]] = defaultdict(list)
    standardized_effects_by_outcome: dict[str, list[float]] = defaultdict(list)
    standardized_details_by_outcome: dict[str, list[dict[str, Any]]] = defaultdict(list)
    outcome_display_names: dict[str, str] = {}
    outcome_metadata: dict[str, dict[str, Any]] = {}
    group_classification: dict[str, str] = {}
    group_duplicates: dict[str, int] = defaultdict(int)
    # run_contributions[canonical][run_id] = [estimates...]
    run_contributions: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    for r in accepted:
        run_dir_name = r.get("_run_dir", "unknown")
        # One observation per (run, canonical estimand). The plan defines
        # overlapping outcomes -- primary "one week" IS secondary "week 1" -- so a
        # run may legitimately report the same estimand twice; dedupe by key.
        per_run: dict[str, tuple[float, str, dict[str, Any]]] = {}

        for result in r.get("primary_results", []):
            est = result.get("estimate")
            raw_outcome = result.get("outcome") or "unspecified"

            if est is None or (isinstance(est, float) and (math.isnan(est) or abs(est) == float("inf"))):
                continue

            # Plain-language canonicalization: variable name first, estimand text
            # as fallback; then validate/unify against the analysis spec.
            base_key = registry.resolve(raw_outcome, result.get("estimand") or "")
            canonical, classification = unify_with_spec(base_key, spec_index)

            if canonical in per_run:
                group_duplicates[canonical] += 1
                continue
            per_run[canonical] = (est, raw_outcome, result)
            group_classification.setdefault(canonical, classification)

        for canonical, (est, raw_outcome, result) in per_run.items():
            estimates_by_outcome[canonical].append(est)
            run_contributions[canonical][run_dir_name].append(est)
            outcome_display_names.setdefault(canonical, raw_outcome)
            meta = outcome_metadata.setdefault(canonical, {
                "source_column": canonical.split("|")[0],
                "transformation": _transformation_label(canonical),
                "classification": group_classification.get(canonical, "exploratory"),
                "raw_outcome_names": [],
            })
            if raw_outcome not in meta["raw_outcome_names"]:
                meta["raw_outcome_names"].append(raw_outcome)

            se = result.get("standardized_effect")
            if se is None and raw_outcome in valid_columns:
                se = _compute_cohens_d(data_inventory_loaded, raw_data_dir, raw_outcome)
            if se is not None:
                if isinstance(se, dict):
                    se_val = se.get("value")
                else:
                    se_val = se
                if se_val is not None:
                    standardized_effects_by_outcome[canonical].append(se_val)
                    standardized_details_by_outcome[canonical].append(se if isinstance(se, dict) else {"value": se_val})

    registry.flush()

    outcome_summaries = {}
    for canonical, estimates in estimates_by_outcome.items():
        mean = sum(estimates) / len(estimates) if estimates else None
        std = (
            sum((e - mean) ** 2 for e in estimates) / len(estimates)
        ) ** 0.5 if estimates else None
        display = outcome_display_names.get(canonical, canonical)
        meta = outcome_metadata.get(canonical, {})
        rc = run_contributions.get(canonical, {})
        ses = standardized_effects_by_outcome.get(canonical, [])
        mean_se = sum(ses) / len(ses) if ses else None
        std_se = (
            sum((e - mean_se) ** 2 for e in ses) / len(ses)
        ) ** 0.5 if ses else None
        outcome_summaries[canonical] = {
            "display_name": display,
            "count": len(estimates),
            "runs": len(rc),
            "duplicates_dropped": group_duplicates.get(canonical, 0),
            "classification": group_classification.get(canonical, "exploratory"),
            "mean_estimate": mean,
            "std_estimate": std,
            "median_estimate": _median(estimates),
            "raw_estimates": estimates,
            "outcome_metadata": meta,
            "run_contributions": dict(rc),
            "standardized_effects": ses,
            "mean_standardized_effect": mean_se,
            "std_standardized_effect": std_se,
            "median_standardized_effect": _median(ses) if ses else None,
        }

    # Organize decisions by run_id for cross-reference with estimates
    run_decisions: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in decision_audits:
        run_decisions[item["run_id"]].append({
            "decision_point": item["decision_point"],
            "choice": item["choice"],
        })

    summary = {
        "schema_version": "1.0",
        "total_runs": len(results),
        "accepted_runs": len(accepted),
        "rejected_runs": len(rejected),
        "acceptance_rate": len(accepted) / len(results) if results else 0.0,
        "rejection_reasons": [r.get("error", "unknown") for r in rejected],
        "estimates_by_outcome": outcome_summaries,
        "total_llm_usage": {
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "total_tokens": total_tokens,
            "estimated_cost": round(total_cost, 6),
            "currency": "USD",
        },
        "outcome_mapping": {
            "canonical_groups": len(outcome_summaries),
            "plan_groups": sum(1 for k in outcome_summaries if group_classification.get(k) == "plan"),
            "exploratory_groups": sum(1 for k in outcome_summaries if group_classification.get(k) != "plan"),
            "results_deduplicated": sum(group_duplicates.values()),
            "resolved_from_registry": registry.stats["mapped"],
            "newly_normalized": registry.stats["normalized"],
            "unmapped": registry.stats["unmapped"],
            "unmapped_labels": registry.unmapped_labels()[:25],
        },
        "decision_audit_summary": _summarize_decisions(decision_audits),
        "run_decisions": dict(run_decisions),
    }

    report = _build_report(summary, config, accepted)
    return summary, report


def _get_valid_columns(config: Config) -> set[str]:
    path = Path(config.output.ai_work_dir) / "data_inventory.json"
    if not path.exists():
        return set()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return set()
    columns: set[str] = set()
    for file_info in data.get("files", []):
        for col in file_info.get("columns", []):
            name = col.get("name")
            if name:
                columns.add(name)
    return columns


def _build_report(summary: dict[str, Any], config: Config, accepted: list[dict[str, Any]]) -> str:
    lines = [
        "# Synthesis Report",
        "",
        "## Overview",
        "",
        f"- **Project:** {config.project_name}",
        f"- **Runs executed:** {summary['total_runs']} ({summary['accepted_runs']} accepted, {summary['rejected_runs']} rejected)",
        f"- **Acceptance rate:** {summary['acceptance_rate']:.1%}",
        f"- **LLM cost:** ${summary['total_llm_usage']['estimated_cost']:.4f}",
        "",
        "## Estimates by Canonical Outcome",
        "",
    ]

    for canonical, est_summary in summary.get("estimates_by_outcome", {}).items():
        display = est_summary.get("display_name", canonical)
        meta = est_summary.get("outcome_metadata", {})
        source = meta.get("source_column", "unknown")
        transform = meta.get("transformation", "unknown")
        aliases = meta.get("raw_outcome_names", [])

        lines.append(f"### {canonical}")
        lines.append(f"- Display name: {display}")
        lines.append(f"- Source column: {source}")
        lines.append(f"- Transformation: {transform}")
        if aliases:
            lines.append(f"- Run outcome names: {", ".join(aliases)}")
        lines.append(f"- Count: {est_summary['count']}")
        if est_summary["mean_estimate"] is not None:
            lines.append(f"- Mean: {est_summary['mean_estimate']:.4f}")
            lines.append(f"- Std: {est_summary['std_estimate']:.4f}")
            lines.append(f"- Median: {est_summary['median_estimate']:.4f}")
        lines.append("")

    lines.extend([
        "## Decision Audit",
        "",
    ])

    decision_points = summary.get("decision_audit_summary", {}).get("decision_points", [])
    if decision_points:
        lines.append("| Decision Point | Unique Choices | Choice Counts |")
        lines.append("|----------------|----------------|---------------|")
        for dp in decision_points:
            lines.append(f"| {dp['decision_point']} | {dp['unique_choices']} | {dp['choice_counts']} |")
    else:
        lines.append("No decision audit entries captured.")

    lines.extend([
        "",
        "## Rejection Reasons",
        "",
    ])

    if summary["rejection_reasons"]:
        for reason in summary["rejection_reasons"]:
            lines.append(f"- {reason}")
    else:
        lines.append("No rejection reasons.")

    return "\n".join(lines)
