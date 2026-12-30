"""Dispatch one isolated analysis run to an OpenCode agent.

The Python orchestrator prepares a self-contained workspace (plan text, compact
schema, optional canonical spec, symlinked raw data, ``TASK.md``) and then hands
control to an OpenCode agent.  The agent reads the plan, executes the analysis
with the data, and writes its artifacts back into the *same* workspace.

This module is the only place that knows how to launch OpenCode, so the
orchestration layer stays independent of any particular runner.  It also owns the
on-disk results contract: whatever shape the agent emits, this module writes the
canonical ``output/results.json`` wrapper that the synthesizer consumes.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from reanalysis_tool.result_validator import (
    audit_spec_vs_code,
    validate_analyses_left_out,
    validate_run_output_lenient,
)
from reanalysis_tool.security_scanner import scan as security_scan

# The OpenCode agent (from the central harness registry) that owns each run.
# AgentManager is the primary orchestrator; it delegates file writes and command
# execution to the CodeExecutor subagent, which holds the required permissions.
DEFAULT_AGENT = "AgentManager"

# Wall-clock budget for one agent session (planning + execution + debug).
DEFAULT_RUN_TIMEOUT = 1800

# The OpenCode process can return before the agent finishes flushing its
# artifacts. Wait for workspace quiescence, but do not burn the full budget
# on a run that never writes results (OpenCode blocks for foreground work).
SETTLE_TIMEOUT = 60
SETTLE_STABLE_FOR = 3.0

def _build_run_prompt(workspace: Path, has_spec: bool) -> str:
    """Build the per-run prompt with absolute paths baked in.

    OpenCode resolves the session working directory to the *repository* root, not
    the run workspace, so agents otherwise waste steps hunting for their inputs
    and exploring the surrounding repo. Inlining absolute paths removes that.
    """
    ws = workspace.resolve()
    plan = ws / "plan_text.md"
    schema = ws / "work" / "compact_schema.json"
    raw = ws / "input" / "raw_data"
    metadata = ws / "input" / "metadata"
    spec_line = (
        f"- Canonical spec (advisory, one reading of the plan): `{ws / 'work' / 'analysis_spec.json'}`\n"
        if has_spec else ""
    )
    return f"""\
Execute the per-run reanalysis task. Your workspace is:

    {ws}

Work ONLY inside that directory. Do NOT explore the surrounding repository, its
source code, or other runs -- everything you need is here:
- `{plan}` -- the full analysis plan. Read it ONCE.
- `{schema}` -- deterministic column metadata; verify column names against it.
{spec_line}- `{raw}` -- the raw data files.
- `{metadata}` -- files that describe the data, such as a data dictionary. The
  folder may be empty. Read these files before you choose columns.
- `{ws / 'TASK.md'}` -- full task instructions.

You are ONE independent analyst of a shared dataset and analysis plan. Other runs
exist in parallel and may interpret the plan differently -- make your own
defensible choices and document them.

Deliverables (write them here):
- `{ws / 'output' / 'results.json'}` -- a JSON object with two lists:
  `primary_results`, the result objects of the analyses that you ran, and
  `analyses_left_out`, the analyses of the plan that the data do not allow, each
  with its `analysis` and its `reason`.
- `{ws / 'output' / 'generated_code.py'}` -- the final executed analysis script.
- `{ws / 'work' / 'DECISIONS.md'}` -- every methodological choice you made.

Rules:
- Keep every file operation inside {ws}.
- Each result object must contain: outcome, estimate, standard_error, p_value,
  n_analytic, confidence_interval, model_summary, estimand, decision_notes.
- Use real columns from the data; never invent column names.
- Before you use a column for a variable of the plan, check what the column
  measures and look at its values, as TASK.md says.
- Do NOT ask questions or request clarification -- make the best defensible choice.
- Stop once the artifacts are written.
"""


def _build_command(
    binary: str,
    agent: str | None,
    model: str | None,
    prompt: str,
    standalone: bool,
    extra_args: tuple[str, ...],
) -> list[str]:
    cmd = [binary, "run"]
    if standalone:
        cmd.append("--standalone")
    cmd.append("--auto")
    cmd += ["--format", "json"]
    if agent:
        cmd += ["--agent", agent]
    if model:
        cmd += ["--model", model]
    cmd += list(extra_args)
    cmd.append(prompt)
    return cmd


# Files the runner writes itself; excluded from quiescence detection.
_RUNNER_OWNED = {"opencode_stdout.txt", "opencode_stderr.txt", "run_result.json"}


def _workspace_signature(workspace: Path) -> tuple[tuple[str, int, int], ...]:
    """Size + mtime fingerprint of every agent-authored file in *workspace*."""
    entries: list[tuple[str, int, int]] = []
    for path in workspace.rglob("*"):
        if not path.is_file() or path.is_symlink():
            continue
        rel = path.relative_to(workspace)
        if rel.parts and rel.parts[0] == "input":
            continue
        if path.name in _RUNNER_OWNED:
            continue
        try:
            st = path.stat()
        except OSError:
            continue
        entries.append((str(rel), st.st_size, st.st_mtime_ns))
    entries.sort()
    return tuple(entries)


def _wait_for_quiescence(
    workspace: Path,
    timeout: float = SETTLE_TIMEOUT,
    stable_for: float = SETTLE_STABLE_FOR,
    poll: float = 1.0,
) -> bool:
    """Wait until the agent stops touching the workspace.

    The OpenCode process can return before the agent finishes flushing its
    artifacts, and a late-running analysis script writes no files while it runs.
    Watching the *whole* workspace (not just ``results.json``) makes completion
    detection far more reliable. Returns True if the workspace settled, False on
    timeout.
    """
    deadline = time.time() + timeout
    last: tuple[tuple[str, int, int], ...] | None = None
    stable_since: float | None = None

    while True:
        sig = _workspace_signature(workspace)
        now = time.time()
        if sig != last:
            stable_since = None
        elif stable_since is None:
            stable_since = now
        elif now - stable_since >= stable_for:
            return True
        last = sig
        if now >= deadline:
            return False
        time.sleep(poll)


def _parse_opencode_usage(stdout: str) -> dict[str, Any]:
    """Sum cost/tokens from ``opencode run --format json`` NDJSON events."""
    cost = 0.0
    prompt_tokens = 0
    completion_tokens = 0
    reasoning_tokens = 0
    steps = 0
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") != "step_finish":
            continue
        part = event.get("part") or {}
        cost += float(part.get("cost") or 0.0)
        tokens = part.get("tokens") or {}
        prompt_tokens += int(tokens.get("input") or 0)
        completion_tokens += int(tokens.get("output") or 0)
        reasoning_tokens += int(tokens.get("reasoning") or 0)
        steps += 1
    return {
        "cost": round(cost, 6),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "total_tokens": prompt_tokens + completion_tokens + reasoning_tokens,
        "steps": steps,
    }


def _write_wrapper(output_dir: Path, result: dict[str, Any]) -> None:
    """Persist the run's results wrapper.

    ``run_result.json`` is owned by the runner and cannot be clobbered by a late
    agent write, so it is the authoritative record for the synthesizer.
    ``results.json`` is kept for compatibility and human inspection.
    """
    payload = json.dumps(result, indent=2, default=str)
    (output_dir / "run_result.json").write_text(payload, encoding="utf-8")
    (output_dir / "results.json").write_text(payload, encoding="utf-8")


def run_opencode(
    workspace: Path,
    spec: Any = None,
    *,
    agent: str | None = None,
    model: str | None = None,
    timeout: int = DEFAULT_RUN_TIMEOUT,
    opencode_bin: str | None = None,
    standalone: bool = False,
    extra_args: tuple[str, ...] = (),
    env: dict[str, str] | None = None,
    settle_timeout: float = SETTLE_TIMEOUT,
    settle_stable_for: float = SETTLE_STABLE_FOR,
    config: Any = None,
    conformance: bool = True,
) -> dict[str, Any]:
    """Run one OpenCode agent session inside *workspace* and normalize results.

    ``spec`` is the optional :class:`AnalysisSpec`; when present the generated
    code is audited against it and findings recorded in the returned dict.
    """
    start = time.time()
    workspace = Path(workspace)
    output_dir = workspace / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    result: dict[str, Any] = {
        "schema_version": "1.0",
        "run_id": workspace.name,
        "validation_status": "failed_execution",
        "primary_results": [],
        "conclusion_classification": "null",
        "execution_time_seconds": 0.0,
        "llm_calls": 0,
        "llm_tokens": 0,
        "llm_cost": 0.0,
        "error": None,
    }

    binary = opencode_bin or shutil.which("opencode")
    if not binary:
        result["error"] = "opencode binary not found on PATH."
        return _finalize(result, start, output_dir)

    has_spec = (workspace / "work" / "analysis_spec.json").exists()
    cmd = _build_command(
        binary, agent or DEFAULT_AGENT, model,
        _build_run_prompt(workspace, has_spec), standalone, extra_args,
    )
    run_env = env if env is not None else os.environ.copy()

    try:
        proc = subprocess.run(
            cmd, cwd=str(workspace), capture_output=True, text=True,
            timeout=timeout, env=run_env, check=False,
        )
    except subprocess.TimeoutExpired:
        result["error"] = f"opencode run timed out after {timeout}s."
        return _finalize(result, start, output_dir)
    except OSError as exc:
        result["error"] = f"Failed to launch opencode: {exc}"
        return _finalize(result, start, output_dir)

    stdout_text = proc.stdout or ""
    (output_dir / "opencode_stdout.txt").write_text(stdout_text, encoding="utf-8")
    (output_dir / "opencode_stderr.txt").write_text(proc.stderr or "", encoding="utf-8")

    usage = _parse_opencode_usage(stdout_text)
    result["llm_usage"] = usage
    result["llm_cost"] = usage["cost"]
    result["llm_tokens"] = usage["total_tokens"]
    result["llm_calls"] = usage["steps"]

    results_path = output_dir / "results.json"
    # The process can return before the agent finishes writing its artifacts;
    # wait for the whole workspace to go quiet before reading its output.
    _wait_for_quiescence(workspace, timeout=settle_timeout, stable_for=settle_stable_for)

    if not results_path.exists():
        result["error"] = (
            f"Agent exited {proc.returncode} without writing output/results.json."
        )
        return _finalize(result, start, output_dir)

    try:
        raw = json.loads(results_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        result["error"] = f"results.json is not valid JSON: {exc}"
        return _finalize(result, start, output_dir)

    # Accept either the wrapper shape or a bare array of records.
    raw_left_out = None
    if isinstance(raw, dict):
        raw_left_out = raw.get("analyses_left_out")
        # A wrapper that only lists analyses left out holds no result record.
        fallback = [] if "analyses_left_out" in raw else raw
        raw_records = raw.get("primary_results", fallback)
    else:
        raw_records = raw

    records, dropped = validate_run_output_lenient(raw_records)
    left_out, dropped_left_out = validate_analyses_left_out(raw_left_out)
    if not records and (not left_out or raw_records):
        # No result and no reason: nobody could tell a finding about the data
        # from an agent that gave up.  A reason for leaving one analysis out
        # does not explain results that were written and are all faulty.
        detail = "; ".join(dropped + dropped_left_out) or "no valid result records"
        result["validation_status"] = "rejected"
        result["error"] = f"Results validation: {detail[:300]}"
        return _finalize(result, start, output_dir)

    result["validation_status"] = "accepted"
    result["primary_results"] = [record.model_dump() for record in records]
    result["analyses_left_out"] = left_out
    result["error"] = None
    if not raw_records:
        # An empty list of results is not a dropped result when the run says
        # why it ran nothing.
        dropped = []
    if dropped or dropped_left_out:
        # Malformed secondary outcomes and entries are dropped, not fatal.
        result["dropped_results"] = dropped + dropped_left_out

    code_path = output_dir / "generated_code.py"
    if code_path.exists():
        code_text = code_path.read_text(encoding="utf-8", errors="replace")
        if spec is not None:
            try:
                findings = audit_spec_vs_code(spec.model_dump(), code_text)
            except Exception:  # noqa: BLE001 - audit is best-effort
                findings = []
            result["spec_audit"] = [f.model_dump() for f in findings]
        try:
            result["security_issues"] = security_scan(code_text)
        except Exception:  # noqa: BLE001 - scan is best-effort
            result["security_issues"] = []

    # Plan fidelity: reject only when the code contradicts an EXPLICIT plan
    # requirement.  Ambiguous or unstated choices are analyst discretion.
    if conformance and config is not None:
        plan_path = workspace / "plan_text.md"
        code_path = output_dir / "generated_code.py"
        if plan_path.exists() and code_path.exists():
            from reanalysis_tool.conformance import check_conformance

            model_name = getattr(config.llm, "conformance_model", None) or config.llm.plan_model
            audit = check_conformance(
                plan_path.read_text(encoding="utf-8", errors="replace"),
                code_path.read_text(encoding="utf-8", errors="replace"),
                model_name,
                base_url=config.llm.base_url,
                api_key_env=config.llm.api_key_env,
                analyses_left_out=left_out,
            )
            result["plan_conformance"] = audit
            if not audit["conforms"] and not audit.get("skipped"):
                result["validation_status"] = "rejected"
                detail = "; ".join(audit["violations"]) or audit.get("reasoning", "")
                result["error"] = f"Plan conformance failed: {detail}"

    return _finalize(result, start, output_dir)


def _finalize(
    result: dict[str, Any], start: float, output_dir: Path,
) -> dict[str, Any]:
    result["execution_time_seconds"] = round(time.time() - start, 3)
    _write_wrapper(output_dir, result)
    return result
