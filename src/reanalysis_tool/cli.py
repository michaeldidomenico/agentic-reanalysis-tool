"""CLI entrypoint for the reanalysis tool."""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import click

from reanalysis_tool.access_control import (
    AccessControl,
    State,
)
from reanalysis_tool.archetypes import allocate_archetypes
from reanalysis_tool.config import load_config
from reanalysis_tool.data_inventory import inspect_data
from reanalysis_tool.executor import execute_run, execute_repl_run
from reanalysis_tool.plan_parser import _extract_text
from reanalysis_tool.plan_parser import parse_plan as run_parse_plan
from reanalysis_tool.synthesizer import synthesize as run_synthesize
from reanalysis_tool.workspace import create_run_workspace


def _find_config(config_path: str | None) -> Path:
    """Resolve config path, auto-discovering config.yaml from CWD if needed."""
    if config_path:
        return Path(config_path)
    # Auto-discover from current working directory
    cwd = Path.cwd()
    candidates = [
        cwd / "config.yaml",
        cwd / "config.yml",
        cwd / ".reanalysis.yaml",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise click.ClickException(
        "No config file specified and no config.yaml found in current directory.\n"
        "Run 'reanalysis init' to scaffold a project, or pass a config path explicitly."
    )


@click.group()
@click.version_option(package_name="reanalysis_tool")
def main() -> None:
    """Agentic Reanalysis Tool."""



@main.command()
@click.option("--path", default=".", help="Target directory for the new project")
def init(path: str) -> None:
    """Scaffold a new analysis project in the target directory."""
    target = Path(path).resolve()
    target.mkdir(parents=True, exist_ok=True)

    # Create directory structure
    for d in [
        target / "input" / "analysis_plan",
        target / "input" / "raw_data",
        target / "input" / "metadata",
    ]:
        d.mkdir(parents=True, exist_ok=True)

    # Create config.yaml
    config_path = target / "config.yaml"
    if not config_path.exists():
        config_template = 'schema_version: "1.0"\nproject_name: "{project_name}"\n\ninput:\n  analysis_plan_dir: "./input/analysis_plan"\n  raw_data_dir: "./input/raw_data"\n  metadata_dir: "./input/metadata"\n\noutput:\n  ai_work_dir: "./ai_work"\n  run_isolation: true\n\nresearcher_simulation:\n  mode: "archetype_stochastic"\n  number_of_runs: 6\n  archetype_sampling:\n    mode: "equal_allocation"\n  force_diversity: false\n  blind_runs: true\n\nllm:\n  provider: "openrouter"\n  plan_model: "upstage/solar-mini-4-5"\n  code_model: "qwen/qwen3-coder-30b-a3b-instruct"\n  debug_model: "deepseek/deepseek-v4.1-flash-1017"\n  temperature: 0.7\n  max_tokens: 4096\n  log_prompts: true\n  log_dir: "./ai_work/logs"\n\nexecution:\n  timeout_seconds: 30\n  debug_retries: 2\n  security_scan: true\n\nvalidation:\n  reject_plan_contradictions: true\n  reject_forbidden_file_access: true\n  reject_missing_primary_outcome_mapping: true\n  reject_empty_analytic_sample: true\n  reject_incompatible_model: true\n'
        config_path.write_text(config_template.format(project_name=target.name), encoding="utf-8")
        click.echo(f"Created {config_path}")
    else:
        click.echo(f"Config already exists: {config_path}")

    # Create .gitignore entries
    gitignore = target / ".gitignore"
    gitignore_entry = "ai_work/\n"
    if gitignore.exists():
        existing = gitignore.read_text(encoding="utf-8")
        if "ai_work/" not in existing:
            gitignore.write_text(existing + gitignore_entry, encoding="utf-8")
    else:
        gitignore.write_text(".venv/\n__pycache__/\n.ruff_cache/\n.pytest_cache/\nai_work/\n", encoding="utf-8")

    click.echo(f"Scaffolded project in {target}")
    click.echo("Next steps:")
    click.echo(f"  1. Place your analysis plan PDF/DOCX in {target / 'input' / 'analysis_plan'}")
    click.echo(f"  2. Place your raw data in {target / 'input' / 'raw_data'}")
    click.echo(f"  3. Run: reanalysis inventory")
    click.echo(f"  4. Run: reanalysis run")
    click.echo(f"  5. Run: reanalysis synthesize")



@main.command()
@click.argument("config_path", type=click.Path(exists=True, dir_okay=False), required=False)
def validate_config(config_path: str | None) -> None:
    """Check config and input structure."""
    cfg = _find_config(config_path)
    config = load_config(str(cfg))
    click.echo("Config loaded successfully.")
    click.echo(f"Project: {config.project_name}")
    click.echo(f"Plan dir: {config.input.analysis_plan_dir}")
    click.echo(f"Raw data dir: {config.input.raw_data_dir}")


@main.command()
@click.argument("config_path", type=click.Path(exists=True, dir_okay=False), required=False)
def inventory(config_path: str | None) -> None:
    """Stage 1: inspect raw data into data_inventory.json."""
    cfg = _find_config(config_path)
    config = load_config(str(cfg))
    access = AccessControl(config)
    access.ensure_state(State.UNINITIALIZED)

    inventory = inspect_data(config)
    out_path = Path(config.output.ai_work_dir) / "data_inventory.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(inventory.model_dump_json(indent=2), encoding="utf-8")
    click.echo(f"Wrote data inventory to {out_path}")
    access.transition_to(State.DATA_INVENTORIED)


@main.command()
@click.argument("config_path", type=click.Path(exists=True, dir_okay=False), required=False)
@click.option("--n-runs", default=None, type=int, help="Override number of runs")
@click.option("--workers", default=4, show_default=True, type=int)
@click.option("--code-model", default=None, help="Model for code generation (default: from config)")
@click.option("--dry-run/--no-dry-run", default=False, help="Dry-run mode (not used in agentic flow)")
@click.option("--raw-plan/--no-raw-plan", default=False, help="Send raw plan text to code generator instead of LLM extraction")
@click.option("--repl/--no-repl", default=False, help="Use REPL-style incremental code execution")
def run(config_path: str | None, n_runs: int | None, workers: int, code_model: str | None, dry_run: bool, raw_plan: bool, repl: bool) -> None:
    """Stage 2: execute isolated analysis runs."""
    cfg = _find_config(config_path)
    config = load_config(str(cfg))
    access = AccessControl(config)
    access.ensure_state(State.DATA_INVENTORIED)

    effective_n_runs = n_runs if n_runs is not None else config.researcher_simulation.number_of_runs
    archetype_ids = allocate_archetypes(effective_n_runs)
    click.echo(f"Executing {len(archetype_ids)} runs with {workers} workers...")

    # Pre-extract raw plan text if --raw-plan is set
    raw_plan_text = None
    if raw_plan:
        plan_dir = Path(config.input.analysis_plan_dir)
        plan_files = [p for p in plan_dir.iterdir() if p.suffix.lower() in {".pdf", ".docx"} and p.is_file()]
        if not plan_files:
            raise FileNotFoundError("No analysis plan PDF/DOCX found.")
        raw_plan_text = _extract_text(plan_files[0])
        click.echo("Using raw plan text (skipping LLM plan extraction).")

    # Load data inventory (shared across runs)
    inventory_path = Path(config.output.ai_work_dir) / "data_inventory.json"
    data_inventory = {}
    if inventory_path.exists():
        try:
            data_inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass

    # Extract plan text once (same PDF for all runs)
    plan_dir = Path(config.input.analysis_plan_dir)
    plan_files = [p for p in plan_dir.iterdir() if p.suffix.lower() in {".pdf", ".docx"} and p.is_file()]
    if not plan_files:
        raise FileNotFoundError("No analysis plan PDF/DOCX found.")
    _extract_text(plan_files[0])

    effective_code_model = code_model or config.llm.code_model
    effective_debug_model = config.llm.debug_model or effective_code_model

    def _execute_single(args: tuple[int, str]) -> None:
        i, archetype_id = args
        run_id = f"run_{i:04d}"
        workspace = create_run_workspace(config, run_id)
        results = {}
        try:
            # Plan extraction: either LLM extraction or raw plan text
            if raw_plan_text is not None:
                extraction_text = raw_plan_text
                (workspace / "work" / "plan_extraction.md").write_text(extraction_text, encoding="utf-8")
            else:
                _plan_extraction, extraction_text, _usage = run_parse_plan(config)
                (workspace / "work" / "plan_extraction.md").write_text(extraction_text, encoding="utf-8")

            # Agent loop
            if repl:
                results = execute_repl_run(
                    config=config,
                    workspace=workspace,
                    plan_extraction=extraction_text,
                    data_inventory=data_inventory,
                    archetype_id=archetype_id,
                    code_model=effective_code_model,
                    debug_model=effective_debug_model,
                )
            else:
                results = execute_run(
                    config=config,
                    workspace=workspace,
                    plan_extraction=extraction_text,
                    data_inventory=data_inventory,
                    archetype_id=archetype_id,
                    code_model=effective_code_model,
                    debug_model=effective_debug_model,
                )
        except Exception as exc:  # noqa: BLE001
            results = {
                "schema_version": "1.0",
                "run_id": run_id,
                "validation_status": "failed_execution",
                "primary_results": [],
                "conclusion_classification": "null",
                "execution_time_seconds": 0.0,
                "llm_calls": 0,
                "llm_tokens": 0,
                "llm_cost": 0.0,
                "error": str(exc),
            }

        # Write results and DECISIONS.md
        output_dir = workspace / "output"
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

        # Write audit log if not already written by executor
        audit_path = output_dir / "audit_log.json"
        if not audit_path.exists():
            audit = {
                "schema_version": "1.0",
                "run_id": run_id,
                "archetype": archetype_id,
                "model": effective_code_model,
                "temperature": config.llm.temperature,
                "prompt_version": "v1.0",
                "plan_hash": "",
                "raw_data_manifest_hash": "",
                "files_accessed": [],
                "files_written": ["work/plan_extraction.md", "work/data_profile.md", "work/analysis.py", "work/DECISIONS.md", "output/results.json"],
                "validation_status": results.get("validation_status", "unknown"),
                "validation_warnings": [],
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S") if "time" in dir() else "2026-01-01T00:00:00",
                "llm_usage": {},
                "debug_retries": 0,
                "llm_calls": results.get("llm_calls", 0),
            }
            (output_dir / "audit_log.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(_execute_single, (i, aid)): i
            for i, aid in enumerate(archetype_ids, start=1)
        }
        for future in as_completed(futures):
            run_idx = futures[future]
            try:
                future.result()
                click.echo(f"Completed run_{run_idx:04d}")
            except Exception as exc:  # noqa: BLE001
                click.echo(f"Run run_{run_idx:04d} failed: {exc}")

    click.echo(f"Completed {len(archetype_ids)} runs.")
    access.transition_to(State.RUNS_COMPLETE)


@main.command()
@click.argument("config_path", type=click.Path(exists=True, dir_okay=False), required=False)
def synthesize(config_path: str | None) -> None:
    """Stage 3: aggregate run outputs into final report."""
    cfg = _find_config(config_path)
    config = load_config(str(cfg))
    access = AccessControl(config)
    access.ensure_state(State.RUNS_COMPLETE)

    summary, report = run_synthesize(config)
    out_dir = Path(config.output.ai_work_dir) / "synthesis"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "final_report.md").write_text(report, encoding="utf-8")
    click.echo(f"Wrote synthesis report to {out_dir / 'final_report.md'}")
    access.transition_to(State.SYNTHESIZED)


@main.command()
@click.argument("config_path", type=click.Path(exists=True, dir_okay=False), required=False)
@click.option("--n-runs", default=None, type=int, help="Override number of runs")
@click.option("--workers", default=4, show_default=True, type=int)
@click.option("--code-model", default=None, help="Model for code generation (default: from config)")
@click.option("--dry-run/--no-dry-run", default=False, help="Dry-run mode (not used in agentic flow)")
@click.option("--raw-plan/--no-raw-plan", default=False, help="Send raw plan text to code generator instead of LLM extraction")
def run_all(config_path: str | None, n_runs: int | None, workers: int, code_model: str | None, dry_run: bool, raw_plan: bool) -> None:
    """Execute all stages in order."""
    ctx = click.get_current_context()
    cfg = _find_config(config_path)
    ctx.invoke(inventory, config_path=str(cfg))
    ctx.invoke(run, config_path=str(cfg), workers=workers, code_model=code_model, dry_run=dry_run, n_runs=n_runs, raw_plan=raw_plan)
    ctx.invoke(synthesize, config_path=str(cfg))


if __name__ == "__main__":
    main()
