---
project_context:
  language: "Python"
  lint_command: "ruff check --fix"
  test_command: "pytest"
---

# Local Project Constraints

- This repository houses the active core development assets for the agentic reanalysis tool.
- Ensure all modules remain self-contained.
- Stack: Python 3.14; package manifest is `pyproject.toml`; source modules are in `src/`.
- Firewall: Python-tailored `.gitignore` present at repository root (bytecode, virtualenvs, caches, research data).
- Validation: run the declared lint/test commands from the repository root.
- Project-level config: `config.yaml` at the project root defines the default analysis project settings.
- Two-level config: harness-level contracts live in `/workspaces/agentic-coding-harness/config/` (`opencode.json`, `AGENTS.universal.md`); project-level settings live in this repo's `AGENTS.md` and `config.yaml`.

## Project Workflow

This project is both a Python package and a runnable analysis project.

### Development workflow
1. Make changes in `src/reanalysis_tool/`
2. Run `ruff check --fix` from the repository root
3. Run `pytest` from the repository root

### Analysis workflow
1. Place analysis plan PDF/DOCX in `input/analysis_plan/`
2. Place raw data in `input/raw_data/`
3. Run `reanalysis inventory` (or `reanalysis run-all` for full pipeline)
4. Run `reanalysis run` to execute isolated analysis runs
5. Run `reanalysis synthesize` to aggregate results

### Execution engine
- Each `reanalysis run` prepares isolated per-run workspaces (`orchestrator.py`) and
  dispatches one OpenCode agent session per workspace (`opencode_runner.py`).
- The OpenCode CLI must be on `PATH`; agents read a shared plan + raw data and write
  `output/results.json`. Requires `OPENROUTER_API_KEY` (or an OpenCode-configured provider).
- `synthesize` consumes the normalized `runs/*/output/results.json` wrappers.
- Analyst sampling temperature comes from `llm.temperature`; each run gets a run-scoped
  `opencode.json` (provider body temperature) since OpenCode V2 ignores per-agent temperature.
- Plan fidelity is enforced by `conformance.py`: reject on explicit plan contradictions only;
  ambiguous or unstated choices are discretion and are not validated.

### Project initialization
Run `reanalysis init --path /path/to/new/project` to scaffold a new analysis project with the standard directory structure and `config.yaml`.

### Config auto-discovery
All `reanalysis` commands auto-discover `config.yaml` from the current working directory. You can also pass an explicit config path: `reanalysis run /path/to/config.yaml`.
