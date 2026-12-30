"""CLI entrypoint for the reanalysis tool."""
from __future__ import annotations

import json
from pathlib import Path

import click

from reanalysis_tool.access_control import (
    AccessControl,
    State,
)
from reanalysis_tool.archetypes import allocate_archetypes
from reanalysis_tool.config import load_config
from reanalysis_tool.data_inventory import inspect_data
from reanalysis_tool.opencode_runner import (
    DEFAULT_AGENT,
    DEFAULT_RUN_TIMEOUT,
    run_opencode,
)
from reanalysis_tool.orchestrator import run_with_agents
from reanalysis_tool.synthesizer import synthesize as run_synthesize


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
        config_template = (
            'schema_version: "1.0"\n'
            'project_name: "{project_name}"\n\n'
            'input:\n'
            '  analysis_plan_dir: "./input/analysis_plan"\n'
            '  raw_data_dir: "./input/raw_data"\n'
            '  metadata_dir: "./input/metadata"\n\n'
            'output:\n'
            '  ai_work_dir: "./ai_work"\n'
            '  run_isolation: true\n\n'
            'researcher_simulation:\n'
            '  mode: "archetype_stochastic"\n'
            '  number_of_runs: 6\n'
            '  archetype_sampling:\n'
            '    mode: "equal_allocation"\n'
            '  force_diversity: false\n'
            '  blind_runs: true\n\n'
            'llm:\n'
            '  provider: "openrouter"\n'
            '  base_url: "https://openrouter.ai/api/v1"\n'
            '  api_key_env: "OPENROUTER_API_KEY"\n'
            '  plan_model: "upstage/solar-mini-4-5"\n'
            '  code_model: "qwen/qwen3-coder-30b-a3b-instruct"\n'
            '  debug_model: "deepseek/deepseek-v4.1-flash-1017"\n'
            '  temperature: 0.7\n'
            '  max_tokens: 4096\n'
            '  log_prompts: true\n'
            '  log_dir: "./ai_work/logs"\n\n'
            'execution:\n'
            '  timeout_seconds: 30\n'
            '  debug_retries: 2\n'
            '  security_scan: true\n\n'
            'validation:\n'
            '  reject_plan_contradictions: true\n'
            '  reject_forbidden_file_access: true\n'
            '  reject_missing_primary_outcome_mapping: true\n'
            '  reject_empty_analytic_sample: true\n'
            '  reject_incompatible_model: true\n'
        )
        config_path.write_text(
            config_template.format(project_name=target.name), encoding="utf-8",
        )
        click.echo(f"Created {config_path}")
    else:
        click.echo(f"Config already exists: {config_path}")

    # Create opencode.json (portable agent config) so the project runs out of the box.
    opencode_path = target / "opencode.json"
    if not opencode_path.exists():
        opencode_template = {
            "$schema": "https://opencode.ai/config.json",
            "model": "openrouter/deepseek/deepseek-v4.1-flash",
            "default_agent": "AgentManager",
            "agents": {
                "AgentManager": {
                    "mode": "primary",
                    "model": "openrouter/deepseek/deepseek-v4.1-flash",
                    "description": (
                        "Independent reanalysis analyst: reads the plan, executes it "
                        "with the data, and writes results."
                    ),
                    "permissions": [
                        {"action": "edit", "resource": "*", "effect": "allow"},
                        {"action": "shell", "resource": "*", "effect": "allow"},
                    ],
                },
            },
        }
        opencode_path.write_text(
            json.dumps(opencode_template, indent=2) + "\n", encoding="utf-8",
        )
        click.echo(f"Created {opencode_path}")
    else:
        click.echo(f"Config already exists: {opencode_path}")

    # Create .gitignore entries
    gitignore = target / ".gitignore"
    gitignore_entry = "ai_work/\n"
    if gitignore.exists():
        existing = gitignore.read_text(encoding="utf-8")
        if "ai_work/" not in existing:
            gitignore.write_text(existing + gitignore_entry, encoding="utf-8")
    else:
        gitignore.write_text(
            ".venv/\n__pycache__/\n.ruff_cache/\n.pytest_cache/\nai_work/\n",
            encoding="utf-8",
        )

    click.echo(f"Scaffolded project in {target}")
    click.echo("Next steps:")
    click.echo(
        f"  1. Place your analysis plan PDF/DOCX in {target / 'input' / 'analysis_plan'}"
    )
    click.echo(f"  2. Place your raw data in {target / 'input' / 'raw_data'}")
    click.echo(
        "  3. Place files that describe the data, such as a data dictionary, in "
        f"{target / 'input' / 'metadata'}"
    )
    click.echo("  4. Run: reanalysis inventory")
    click.echo("  5. Run: reanalysis run")
    click.echo("  6. Run: reanalysis synthesize")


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

    inventory_result = inspect_data(config)
    out_path = Path(config.output.ai_work_dir) / "data_inventory.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(inventory_result.model_dump_json(indent=2), encoding="utf-8")
    click.echo(f"Wrote data inventory to {out_path}")
    access.transition_to(State.DATA_INVENTORIED)


@main.command()
@click.argument("config_path", type=click.Path(exists=True, dir_okay=False), required=False)
@click.option("--n-runs", default=None, type=int, help="Override number of runs")
@click.option("--workers", default=4, show_default=True, type=int,
              help="Parallel OpenCode agent sessions")
@click.option("--agent", default=None,
              help=f"OpenCode agent to run each analysis (default: {DEFAULT_AGENT})")
@click.option("--model", default=None,
              help="OpenCode model override, e.g. openrouter/deepseek/deepseek-v4.1-flash")
@click.option("--run-timeout", default=DEFAULT_RUN_TIMEOUT, show_default=True, type=int,
              help="Wall-clock budget per agent session (seconds)")
@click.option("--temperature", default=None, type=float,
              help="Analyst sampling temperature (default: from config; non-zero enables variability)")
@click.option("--conformance/--no-conformance", default=True,
              help="Reject runs whose code contradicts an explicit plan requirement")
@click.option("--standalone/--shared", default=False,
              help="Run each agent on a private server instead of the shared service")
def run(config_path: str | None, n_runs: int | None, workers: int,
        agent: str | None, model: str | None, run_timeout: int,
        temperature: float | None, conformance: bool, standalone: bool) -> None:
    """Stage 2: execute isolated analysis runs with OpenCode agents."""
    cfg = _find_config(config_path)
    config = load_config(str(cfg))
    access = AccessControl(config)
    access.ensure_state(State.DATA_INVENTORIED)

    n = n_runs if n_runs is not None else config.researcher_simulation.number_of_runs
    if temperature is not None:
        config.llm.temperature = temperature
    archetype_ids = allocate_archetypes(n)
    click.echo(
        f"Executing {len(archetype_ids)} isolated runs with "
        f"{min(workers, len(archetype_ids))} workers (agent={agent or DEFAULT_AGENT}, "
        f"temperature={config.llm.temperature})..."
    )

    runs_dir = Path(config.output.ai_work_dir) / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    workspaces = [runs_dir / f"run_{i:04d}" for i in range(1, len(archetype_ids) + 1)]

    def runner(workspace: Path, spec) -> dict:
        return run_opencode(
            workspace, spec, agent=agent, model=model, timeout=run_timeout,
            config=config, conformance=conformance, standalone=standalone,
        )

    results = run_with_agents(
        config, workspaces, archetype_ids, runner, workers=workers,
    )

    for r in results:
        status = r.get("validation_status", "?")
        elapsed = r.get("execution_time_seconds", 0) or 0
        click.echo(f"  {r.get('run_id')}: {status} ({elapsed:.1f}s)")

    accepted = sum(1 for r in results if r.get("validation_status") == "accepted")
    click.echo(f"Completed {accepted}/{len(results)} runs accepted.")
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
@click.option("--agent", default=None,
              help=f"OpenCode agent to run each analysis (default: {DEFAULT_AGENT})")
@click.option("--model", default=None, help="OpenCode model override")
@click.option("--run-timeout", default=DEFAULT_RUN_TIMEOUT, show_default=True, type=int)
@click.option("--temperature", default=None, type=float)
@click.option("--conformance/--no-conformance", default=True)
@click.option("--standalone/--shared", default=False)
def run_all(config_path: str | None, n_runs: int | None, workers: int,
            agent: str | None, model: str | None, run_timeout: int,
            temperature: float | None, conformance: bool, standalone: bool) -> None:
    """Execute all stages in order."""
    ctx = click.get_current_context()
    cfg = _find_config(config_path)
    ctx.invoke(inventory, config_path=str(cfg))
    ctx.invoke(run, config_path=str(cfg), n_runs=n_runs, workers=workers,
               agent=agent, model=model, run_timeout=run_timeout,
               temperature=temperature, conformance=conformance, standalone=standalone)
    ctx.invoke(synthesize, config_path=str(cfg))


if __name__ == "__main__":
    main()
