# Agentic Reanalysis Tool

Estimate **researcher-decision uncertainty** in a pre-analysis plan.

You give the tool one pre-analysis plan and one raw dataset. The tool executes the
plan many times, independently, each time letting an AI analyst make its own
defensible choices where the plan is silent (missing-data handling, covariate
adjustment, standard errors, derived outcomes, ...). It then reports how the
estimated effect and the methodological choices vary across runs.

Runs are executed by [OpenCode](https://opencode.ai) agents, one isolated
workspace per run, so every run sees only the shared plan and data — never the
other runs.

---

## Requirements

- Python 3.14+
- The [OpenCode CLI](https://opencode.ai) on your `PATH` (`opencode --version`)
- An OpenRouter API key (or any OpenCode-configured provider)

## Install

```bash
pip install -e .
```

## Provide your keys

The OpenCode agents need a model provider. Export your key before running:

```bash
export OPENROUTER_API_KEY="sk-or-..."
```

OpenCode reads this key automatically. The same key is used by the optional
canonical-spec extraction step; if it is absent, runs still execute from the raw
plan text alone.

OpenCode agent/model selection is inherited from the project `opencode.json`
bridge (see `run-agent.sh` at the harness root). You can override the model per
run with `--model`.

## Set up a project

```bash
reanalysis init --path /path/to/my_project
cd /path/to/my_project
```

Then:

1. Put your analysis plan (PDF or DOCX) in `input/analysis_plan/`.
2. Put your raw data (CSV or Excel) in `input/raw_data/`.
3. Put files that describe the data, such as a data dictionary, in `input/metadata/`.
   Each agent gets its own copy of every file there and is told to read them before
   it chooses columns. Do this whenever the names of the columns do not say what the
   columns measure. Plain text files, such as `.csv`, `.md` and `.txt`, are the
   safest choice, because nobody has checked whether an agent can read a PDF or a
   Word file. The tool does not treat these files as data.
4. Edit `config.yaml` (number of runs, model, timeouts).

## Run

```bash
# Full pipeline: inventory -> run -> synthesize
reanalysis run-all --n-runs 6 --workers 4

# Or stage by stage:
reanalysis inventory
reanalysis run --n-runs 6 --workers 4
reanalysis synthesize
```

Useful `run` options:

| Option | Meaning |
|---|---|
| `--n-runs` | Number of independent runs (overrides `config.yaml`) |
| `--workers` | Parallel agent sessions |
| `--agent` | OpenCode agent to run each analysis (default `AgentManager`) |
| `--model` | OpenCode model override, e.g. `openrouter/deepseek/deepseek-v4.1-flash` |
| `--run-timeout` | Wall-clock budget per agent session, seconds |
| `--temperature` | Analyst sampling temperature (default: `llm.temperature` in `config.yaml`) |
| `--conformance` / `--no-conformance` | Reject runs whose code contradicts an explicit plan requirement (default: on) |

## How a run works

For each run the orchestrator creates an isolated workspace and then hands it to
an OpenCode agent:

```
ai_work/runs/run_0001/
├── TASK.md                 # the per-run instructions
├── plan_text.md            # the analysis plan, verbatim (shared)
├── input/raw_data/         # symlinks to the shared raw data
├── input/metadata/         # this run's copy of the files that describe the data
├── work/
│   ├── compact_schema.json # deterministic column metadata (shared)
│   ├── analysis_spec.json  # optional canonical spec (best-effort)
│   └── DECISIONS.md        # the agent's documented choices
└── output/
    ├── results.json        # normalized results (consumed by synthesis)
    ├── generated_code.py   # the executed analysis script
    └── opencode_*.txt      # agent stdout/stderr
```

`reanalysis synthesize` reads every `runs/*/output/results.json`, groups estimates
by outcome, and summarizes the distribution of effects plus the decision patterns
across runs.

## Stochasticity and plan fidelity

Runs are intentionally **non-deterministic**. The analyst agent samples at a non-zero
temperature (`llm.temperature`, default `0.7`), so independent runs make different
defensible choices — the variation is the signal, not noise.

The analysis plan is the source of truth:

- Anything the plan states **explicitly** must be followed, and a plan-fidelity
  auditor rejects any run whose code contradicts an explicit requirement.
- Anything the plan leaves **ambiguous, silent, or vague** is analyst discretion.
  Those choices are recorded in `work/DECISIONS.md` and `decision_notes`, and are
  deliberately **not** validated.

The optional `work/analysis_spec.json` is an advisory reading produced by a
deterministic extractor; it is not binding, and the analyst may deviate from it
wherever the plan is silent.

## Outputs

- `ai_work/synthesis/summary.json` — machine-readable aggregates
- `ai_work/synthesis/final_report.md` — human-readable report
- `ai_work/runs/run_XXXX/` — per-run artifacts (code, decisions, logs)

## Try it on the bundled example

```bash
cd examples/nycha_attempt2
reanalysis run-all
```

## Development

```bash
ruff check --fix
pytest
```

## Notes on scope

- The generated analysis code is scanned for dangerous operations
  (`security_scanner.py`) and results are schema-validated
  (`result_validator.py`) before a run is accepted.
- Failed runs are recorded, not hidden: `synthesis` reports acceptance rate and
  rejection reasons.
- This is a single-user research tool. It is not a multi-tenant service.
