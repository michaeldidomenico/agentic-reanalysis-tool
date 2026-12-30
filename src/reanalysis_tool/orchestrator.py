"""Thin orchestrator: prepare per-run workspaces, then delegate.

The orchestrator owns everything that must be *identical* across runs (the
analysis plan text, the compact data schema, the raw data symlinks) and creates
one isolated workspace per run.  It then hands each workspace to a pluggable
``runner``.  In production the runner is :mod:`reanalysis_tool.opencode_runner`,
which dispatches an OpenCode agent; in tests it can be any callable.
"""
from __future__ import annotations

import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from reanalysis_tool.config import Config
from reanalysis_tool.data_inventory import compact_schema_summary
from reanalysis_tool.metadata_text import describe_data_files
from reanalysis_tool.plan_parser import _extract_text
from reanalysis_tool.spec_generator import AnalysisSpec, extract_analysis_spec, save_spec

DATA_EXTENSIONS = {".csv", ".xlsx", ".xls", ".parquet", ".tsv", ".tab", ".txt"}


# ── Instructions written into every run workspace ───────────────────────

TASK_INSTRUCTIONS = """\
# Per-Run Analysis Task

You are executing ONE independent analysis of the same dataset and plan.
Multiple runs like yours exist in parallel -- each may make different choices.

## Workspace
Work ONLY inside this workspace directory. Do NOT explore the surrounding
repository, its source code, or other runs. Do NOT ask questions or request
clarification -- make the best defensible choice and proceed.

## Authority: the plan
The analysis plan is the source of truth.
- Anything the plan states **explicitly** MUST be followed exactly.
- Anything the plan leaves **ambiguous, silent, or vague** is YOUR decision. Make a
  defensible choice and document it in `work/DECISIONS.md` and `decision_notes`.
  Do NOT treat the plan's silence as a requirement.

## Your Inputs
- `plan_text.md` -- the full analysis plan, extracted verbatim.
- `work/compact_schema.json` -- deterministic column metadata for all raw data
  files (names, dtypes, missing rates, sample values). Use these to verify your
  code references real columns.
- `work/analysis_spec.json` -- **optional, advisory**. If present it is ONE
  defensible reading of the plan produced by a deterministic extractor. It is
  useful context, but it is NOT binding: follow the plan's explicit requirements,
  and where the extractor's spec is a default or an inference (rather than explicit
  plan language), you may choose differently. If it is absent, work from
  `plan_text.md` directly.
- `input/raw_data/` -- raw data files (CSV, Parquet, Excel).
- `input/metadata/` -- files from the researcher that describe the data, such as a
  data dictionary. The folder is empty if the researcher gave none. Read these
  files before you choose columns: a column's name alone may not tell you what
  the column measures.

## Matching columns to the plan
For each variable of the plan (an outcome, the treatment, a covariate, a block or
stratum), decide which column of the data it is.
1. To find the column, first use the files in `input/metadata/`, if there are any:
   they say what each column measures.
2. If they do not settle it, and the plan does not name the column, look for the
   best column yourself. A similar name is a reason to consider a column, not a
   reason to choose it. Look at the column's values in the whole data: its type,
   its distinct values, and how many values are missing. Compare them with what
   the plan says about the variable. If the plan describes a binary variable and
   the column is not binary, do not choose the column for its name.
3. `work/analysis_spec.json`, if present, names columns too. They are one reading
   of the plan, so check each of them in the same way before you use it.
4. Record each such choice and its reason in `work/DECISIONS.md`.

## When an analysis cannot be done
Do not run an analysis that the data do not allow. The data do not allow an
analysis when:
- there is no column for the outcome, or no column for the treatment;
- the plan's design requires a variable, such as the blocks or strata of a
  blocked design, and no column records it;
- the outcome or the treatment is constant among the rows that the analysis uses;
- too much of the data is missing for the analysis to estimate what the plan
  intends. If the plan says how to treat missing data, follow the plan. Say how
  much is missing and why that is too much;
- the data have another fault that you cannot repair in a defensible way, such as
  repeated IDs where the plan expects one row per unit.
Do not put a column that measures something else in its place, and do not make up
data. List the analysis in `analyses_left_out` in `output/results.json`, with the
reason. Give the numbers that support the reason, and compute them in
`output/generated_code.py`. A difficult analysis is not an analysis that the data
do not allow. `work/analysis_spec.json` may list analyses that it
left out. It was written from a sample of the rows, so check each one against the
whole data: you may run an analysis that it left out, or leave out one that it
kept.

## What You Must Produce
- `output/results.json` -- a JSON object with two lists:
    {"primary_results": [...], "analyses_left_out": [...]}
  `primary_results` has one result object per analysis that you ran. Every
  result object must contain:
    outcome, estimate, standard_error, p_value, n_analytic, confidence_interval,
    model_summary, estimand, decision_notes
  `analyses_left_out` has one object per analysis of the plan that you did not
  run, with two texts: `analysis`, which names the analysis in the plan's words,
  and `reason`. It is an empty list if you ran every analysis. A run with no
  result is acceptable only if this list says why.
- `output/generated_code.py` -- your final executed analysis script.
- `work/DECISIONS.md` -- document every methodological choice not specified in
  the analysis plan (missing data handling, covariate selection, SE type, etc.).

## Execution Rules
1. Read the plan (and the spec, if present). Every column in your code MUST be a
   real column of the data, written with its EXACT name. Do NOT invent columns.
2. Load data from `input/raw_data/`. Check actual column names match the plan/spec.
3. Apply any exclusion rules BEFORE fitting models.
4. Create derived outcome variables as described in the plan/spec transformations.
5. Fit models using statsmodels (smf.ols or smf.logit) with the requested
   variance estimator.
6. Write results to `output/results.json` as a valid JSON object, in the form
   given above.
7. If you get errors, diagnose them from the actual traceback and fix the issue.
8. Common pitfalls:
   - After exclusions, some categorical columns may collapse to 1 level -> drop
     them from the formula. Keep every exclusion that the plan requires.
   - Outcome variables are often DERIVED (not raw columns) -> compute them first.
   - Treatment must have BOTH levels (0 and 1) remaining after filtering. If it
     does not, and the plan requires the filter, leave the analysis out.
"""


def _write_opencode_config(workspace: Path, provider: str, temperature: float | None) -> None:
    """Write a run-scoped OpenCode config that sets the analyst sampling temperature.

    OpenCode V2 does not send per-agent ``request.body.temperature``; sampling
    temperature is configured on the provider/model.  A config placed in the run
    workspace is discovered from the agent's working directory and merged over the
    project-level bridge, so this controls the analyst without editing shared config.
    """
    if temperature is None:
        return
    payload = {
        "$schema": "https://opencode.ai/config.json",
        "providers": {
            provider: {"body": {"temperature": float(temperature)}},
        },
    }
    (workspace / "opencode.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8",
    )


def _copy_metadata(source: Path, destination: Path) -> None:
    """Give one agent its own copy of the files that describe the data.

    These files, such as a data dictionary, say what each column means.  They are
    copied and not linked, unlike the raw data, for two reasons.  They are small.
    And an agent that wrote to a link would change the researcher's original and
    what every other agent reads.  A copy also keeps, in the run folder, exactly
    what that agent was given.

    The destination always exists, even if empty, because TASK.md names it.
    """
    destination.mkdir(parents=True, exist_ok=True)
    if not source.is_dir():
        return
    for path in sorted(source.rglob("*")):
        relative = path.relative_to(source)
        # Hidden files and folders (.DS_Store, .git, an editor's lock file) are
        # not part of a codebook.  The file's type is not checked: a codebook
        # may be a README with no extension.
        if any(part.startswith(".") for part in relative.parts):
            continue
        if path.is_file():
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)


def _prepare_workspace(
    config: Config,
    workspace: Path,
    plan_id: str,
    archetype_id: str,
    schema_summary: dict[str, Any],
    plan_extraction_text: str,
    spec: AnalysisSpec | None,
) -> AnalysisSpec | None:
    """Populate an isolated workspace with everything an agent needs.

    ``spec`` is extracted ONCE per batch (see :func:`run_with_agents`) and written
    into every workspace. A missing spec is NOT fatal: the agent can still work
    from ``plan_text.md``.
    """
    # Copy raw inputs (symlink to avoid duplicating large datasets)
    raw_src = Path(config.input.raw_data_dir)
    raw_dst = workspace / "input" / "raw_data"
    raw_dst.mkdir(parents=True, exist_ok=True)

    if raw_src.exists():
        for f in raw_src.iterdir():
            if f.is_file() and f.suffix.lower() in DATA_EXTENSIONS:
                target = raw_dst / f.name
                if not target.exists():
                    try:
                        target.symlink_to(f.resolve())
                    except (OSError, NotImplementedError):
                        target.write_bytes(f.read_bytes())

    _copy_metadata(Path(config.input.metadata_dir), workspace / "input" / "metadata")

    # Plan text (verbatim, shared across runs)
    (workspace / "input" / "analysis_plan").mkdir(parents=True, exist_ok=True)
    (workspace / "plan_text.md").write_text(plan_extraction_text, encoding="utf-8")

    # Compact schema (deterministic)
    (workspace / "work").mkdir(parents=True, exist_ok=True)
    (workspace / "work" / "compact_schema.json").write_text(
        json.dumps(schema_summary, indent=2, default=str), encoding="utf-8",
    )

    # Instructions
    (workspace / "TASK.md").write_text(TASK_INSTRUCTIONS, encoding="utf-8")

    # Sampling temperature for the analyst agent (non-zero enables variability)
    _write_opencode_config(workspace, config.llm.provider, config.llm.temperature)

    # Write the shared canonical spec (advisory), labeled per run.
    if spec is not None:
        labeled = spec.model_copy(update={"spec_id": archetype_id or spec.spec_id})
        save_spec(labeled, workspace)
    return spec


def _run_worker(
    config: Config,
    workspace: Path,
    plan_id: str,
    archetype_id: str,
    schema_summary: dict[str, Any],
    plan_extraction_text: str,
    spec: AnalysisSpec | None,
    runner,
) -> dict[str, Any]:
    """Prepare a workspace, then invoke the external runner."""
    t0 = time.time()
    workspace.mkdir(parents=True, exist_ok=True)

    _prepare_workspace(
        config, workspace, plan_id, archetype_id,
        schema_summary, plan_extraction_text, spec,
    )

    try:
        result = runner(workspace, spec)
    except Exception as exc:  # noqa: BLE001 - never let one run kill the batch
        elapsed = round(time.time() - t0, 3)
        result = {
            "schema_version": "1.0",
            "run_id": workspace.name,
            "validation_status": "failed_execution",
            "primary_results": [],
            "conclusion_classification": "null",
            "execution_time_seconds": elapsed,
            "llm_calls": 0,
            "llm_tokens": 0,
            "llm_cost": 0.0,
            "error": f"Runner raised: {exc}",
        }

    result.setdefault("run_id", workspace.name)
    result.setdefault("schema_version", "1.0")
    return result


def run_with_agents(
    config: Config,
    workspaces: list[Path],
    archetypes: list[str],
    runner,
    *,
    workers: int | None = None,
) -> list[dict[str, Any]]:
    """Prepare all workspaces, then call *runner* for each in parallel.

    ``runner`` receives ``(workspace: Path, spec: AnalysisSpec | None)`` and must
    return a dict matching the standard results contract.
    """
    raw_dir = Path(config.input.raw_data_dir)
    schema_summary = compact_schema_summary(raw_dir, max_rows=1000)

    plan_dir = Path(config.input.analysis_plan_dir)
    plan_file = next(plan_dir.glob("*"), None) if plan_dir.exists() else None
    plan_extraction_text = _extract_text(plan_file) if plan_file else ""
    plan_id = plan_file.stem if plan_file else "unknown"

    # Extract the canonical spec ONCE for the whole batch. It is deterministic
    # (temperature 0) and derived from the shared plan + schema, so per-run
    # extraction only added ~30s and an LLM call to every run's critical path.
    spec: AnalysisSpec | None = None
    try:
        spec, _ = extract_analysis_spec(
            config, plan_extraction_text, schema_summary,
            data_profile="", plan_id=plan_id, spec_id="shared",
            data_description=describe_data_files(Path(config.input.metadata_dir)),
        )
    except Exception:  # noqa: BLE001 - spec extraction is best-effort
        spec = None

    max_workers = workers or min(len(workspaces), 8) or 1
    futures = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for ws, arch in zip(workspaces, archetypes):
            fut = pool.submit(
                _run_worker,
                config, ws, plan_id, arch,
                schema_summary, plan_extraction_text,
                spec, runner,
            )
            futures.append(fut)

        results = [f.result() for f in as_completed(futures)]
    results.sort(key=lambda r: r.get("run_id", ""))
    return results
