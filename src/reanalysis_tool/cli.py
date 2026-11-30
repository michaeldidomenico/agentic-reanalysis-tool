"""CLI entrypoint for the reanalysis tool."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import click
import yaml

from reanalysis_tool.access_control import (
    AccessControl,
    State,
)
from reanalysis_tool.archetypes import allocate_archetypes
from reanalysis_tool.config import load_config
from reanalysis_tool.data_inventory import inspect_data
from reanalysis_tool.executor import execute_spec
from reanalysis_tool.plan_parser import _extract_text, parse_plan as run_parse_plan
from reanalysis_tool.spec_generator import generate_spec
from reanalysis_tool.synthesizer import synthesize as run_synthesize
from reanalysis_tool.validator import ValidationResult, validate_spec
from reanalysis_tool.workspace import create_run_workspace


@click.group()
@click.version_option(package_name="reanalysis_tool")
def main() -> None:
    """Agentic Reanalysis Tool."""


@main.command()
@click.argument("config_path", type=click.Path(exists=True, dir_okay=False))
def init(config_path: str) -> None:
    """Scaffold an example project structure."""
    click.echo("Project initialization is not implemented in the PoC scaffold.")
    raise click.ClickException("Not implemented")


@main.command()
@click.argument("config_path", type=click.Path(exists=True, dir_okay=False))
def validate_config(config_path: str) -> None:
    """Check config and input structure."""
    config = load_config(config_path)
    click.echo("Config loaded successfully.")
    click.echo(f"Project: {config.project_name}")
    click.echo(f"Plan dir: {config.input.analysis_plan_dir}")
    click.echo(f"Raw data dir: {config.input.raw_data_dir}")


@main.command()
@click.argument("config_path", type=click.Path(exists=True, dir_okay=False))
def parse_plan(config_path: str) -> None:
    """Stage 1: parse analysis plan into plan_contract.json and plan_evidence.yaml."""
    config = load_config(config_path)
    access = AccessControl(config)
    access.ensure_state(State.UNINITIALIZED)

    plan_evidence, plan_contract = run_parse_plan(config)
    out_dir = Path(config.output.ai_work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    evidence_path = out_dir / "plan_evidence.yaml"
    evidence_path.write_text(yaml.dump(plan_evidence.model_dump(mode="json"), default_flow_style=False, sort_keys=False), encoding="utf-8")
    click.echo(f"Wrote plan evidence to {evidence_path}")

    contract_path = out_dir / "plan_contract.json"
    contract_path.write_text(plan_contract.model_dump_json(indent=2), encoding="utf-8")
    click.echo(f"Wrote plan contract to {contract_path}")

    usage_path = out_dir / "plan_parse_usage.json"
    if usage_path.exists():
        try:
            usage = json.loads(usage_path.read_text(encoding="utf-8"))
            tokens = usage.get("total_tokens")
            cost = usage.get("cost")
            parts = []
            if tokens is not None:
                parts.append(f"{tokens} tokens")
            if cost is not None:
                parts.append(f"${cost:.4f}")
            if parts:
                click.echo(f"Plan parse LLM usage: {', '.join(parts)}")
        except json.JSONDecodeError:
            pass

    access.transition_to(State.PLAN_PARSED)


@main.command()
@click.argument("config_path", type=click.Path(exists=True, dir_okay=False))
def inventory(config_path: str) -> None:
    """Stage 2: inspect raw data into data_inventory.json."""
    config = load_config(config_path)
    access = AccessControl(config)
    access.ensure_state(State.PLAN_PARSED)

    inventory = inspect_data(config)
    out_path = Path(config.output.ai_work_dir) / "data_inventory.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(inventory.model_dump_json(indent=2), encoding="utf-8")
    click.echo(f"Wrote data inventory to {out_path}")
    access.transition_to(State.DATA_INVENTORIED)


@main.command()
@click.argument("config_path", type=click.Path(exists=True, dir_okay=False))
@click.option("--n-runs", default=60, show_default=True, type=int)
@click.option("--workers", default=4, show_default=True, type=int)
@click.option("--code-model", default=None, help="Model for code generation (default: qwen/qwen3-coder-flash)")
@click.option("--review-model", default=None, help="Model for LLM code review (default: openai/gpt-4o-mini)")
@click.option("--dry-run/--no-dry-run", default=True, help="Enable dry-run validation before execution")
@click.option("--llm-review/--no-llm-review", default=True, help="Enable LLM code review")
@click.option("--retry-failures", default=0, show_default=True, type=int, help="Number of retries for failed code execution")
def run(config_path: str, n_runs: int, workers: int, code_model: str | None, review_model: str | None, dry_run: bool, llm_review: bool, retry_failures: int) -> None:
    """Stage 3: execute isolated analysis runs."""
    config = load_config(config_path)
    access = AccessControl(config)
    access.ensure_state(State.DATA_INVENTORIED)

    effective_n_runs = config.researcher_simulation.number_of_runs
    archetype_ids = allocate_archetypes(effective_n_runs)
    click.echo(f"Executing {len(archetype_ids)} runs with {workers} workers...")
    click.echo(f"Dry-run: {dry_run}, LLM review: {llm_review}, Retries: {retry_failures}")

    # Load shared data inventory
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
    plan_text = _extract_text(plan_files[0])

    # Determine models
    effective_code_model = code_model or "qwen/qwen3-coder-flash"
    effective_review_model = review_model or "openai/gpt-4o-mini"

    def _execute_single(args: tuple[int, str]) -> None:
        i, archetype_id = args
        run_id = f"run_{i:04d}"
        workspace = create_run_workspace(config, run_id)
        spec = {}
        validation = None
        llm_usage = None
        try:
            # Each run independently generates analysis spec from plan text + data inventory
            spec, llm_usage = generate_spec(config, workspace, run_id, archetype_id, plan_text, data_inventory)
            validation = validate_spec(spec, {}, data_inventory, config, workspace)
            spec_path = workspace / "work" / "analysis_spec.json"
            spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")

            if validation.accepted:
                results = execute_spec(
                    spec, workspace,
                    data_inventory=data_inventory,
                    model=effective_code_model,
                    use_dry_run=dry_run,
                    use_llm_review=llm_review,
                    review_model=effective_review_model,
                    max_retries=retry_failures,
                )
            else:
                results = {
                    "schema_version": "1.0",
                    "run_id": run_id,
                    "validation_status": "rejected",
                    "primary_results": [],
                    "conclusion_classification": "null",
                    "execution_time_seconds": 0.0,
                    "error": "; ".join(validation.errors),
                }
        except Exception as exc: # BLE001 allowed for orchestration
            results = {
                "schema_version": "1.0",
                "run_id": run_id,
                "validation_status": "failed_execution",
                "primary_results": [],
                "conclusion_classification": "null",
                "execution_time_seconds": 0.0,
                "error": str(exc),
            }

        (workspace / "output" / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        audit = {
            "schema_version": "1.0",
            "run_id": run_id,
            "archetype": archetype_id,
            "model": config.llm.model,
            "temperature": config.llm.temperature,
            "prompt_version": "v1.0",
            "plan_contract_hash": "",
            "raw_data_manifest_hash": "",
            "files_accessed": spec.get("files_to_use", []) if isinstance(spec, dict) else [],
            "files_written": ["output/results.json"],
            "validation_status": results.get("validation_status", "unknown"),
            "validation_warnings": validation.warnings if isinstance(validation, ValidationResult) else [],
            "timestamp": "2026-10-23T00:00:00",
            "llm_usage": llm_usage,
        }
        (workspace / "output" / "audit_log.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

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
            except Exception as exc:
                click.echo(f"Run run_{run_idx:04d} failed: {exc}")

    click.echo(f"Completed {len(archetype_ids)} runs.")
    access.transition_to(State.RUNS_COMPLETE)


@main.command()
@click.argument("config_path", type=click.Path(exists=True, dir_okay=False))
def synthesize(config_path: str) -> None:
    """Stage 4: aggregate run outputs into final report."""
    config = load_config(config_path)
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
@click.argument("config_path", type=click.Path(exists=True, dir_okay=False))
@click.option("--n-runs", default=60, show_default=True, type=int)
@click.option("--workers", default=4, show_default=True, type=int)
@click.option("--code-model", default=None, help="Model for code generation (default: qwen/qwen3-coder-flash)")
@click.option("--review-model", default=None, help="Model for LLM code review (default: openai/gpt-4o-mini)")
@click.option("--dry-run/--no-dry-run", default=True, help="Enable dry-run validation before execution")
@click.option("--llm-review/--no-llm-review", default=True, help="Enable LLM code review")
@click.option("--retry-failures", default=0, show_default=True, type=int, help="Number of retries for failed code execution")
def run_all(config_path: str, n_runs: int, workers: int, code_model: str | None, review_model: str | None, dry_run: bool, llm_review: bool, retry_failures: int) -> None:
    """Execute all stages in order."""
    ctx = click.get_current_context()
    ctx.invoke(parse_plan, config_path=config_path)
    ctx.invoke(inventory, config_path=config_path)
    ctx.invoke(run, config_path=config_path, workers=workers, code_model=code_model, review_model=review_model, dry_run=dry_run, llm_review=llm_review, retry_failures=retry_failures)
    ctx.invoke(synthesize, config_path=config_path)


if __name__ == "__main__":
    main()
