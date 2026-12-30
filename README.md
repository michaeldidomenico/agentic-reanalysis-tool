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

To use a service other than OpenRouter, see
[Choose a model service](#choose-a-model-service).

## Set up a project

```bash
reanalysis init --path /path/to/my_project
cd /path/to/my_project
```

Then:

1. Put your analysis plan (PDF or DOCX) in `input/analysis_plan/`.
2. Put your raw data (CSV or Excel) in `input/raw_data/`.
3. Edit `config.yaml` (number of runs, model, timeouts).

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

## Choose a model service

The OpenCode agents use a model to do each analysis. You choose that model with
`--model`. The tool also asks a model to do two other jobs. Before the runs, the model
writes a summary of the plan. After each run, the model compares the run's code with
the plan. The `provider` line in your project's `config.yaml` names the service that
does these two jobs:

```yaml
llm:
  provider: "openrouter"
```

With this line the tool sends both jobs to OpenRouter and reads your key from
`OPENROUTER_API_KEY`.

The `plan_model` line in `config.yaml` names the model for these two jobs. Each service
has its own list of models, so change this line when you change `provider`. If you do
not set the key, the tool skips the summary and the comparison. It can then mark a run
`accepted` although nothing has compared its code with the plan.

You can use any other service that accepts requests in OpenAI's format. It can be a
service that your university runs, or a model on your own hardware. Make up a
name for it and write that name as `provider`. Then add two lines. `base_url` is the
web address of the service. `api_key_env` is the name of the environment variable that
holds your key:

```yaml
llm:
  provider: "my-service"
  base_url: "https://models.example.edu/v1"
  api_key_env: "MY_SERVICE_KEY"
```

Use the same name for the service in your OpenCode settings. The tool writes the
sampling temperature for the analysis agents under that name.

## Example: a service other than OpenRouter

This example uses [Lumen](https://lumen.computes.illinois.edu), which the University
of Illinois runs for its own users. For another service, change the name, the address,
the name of the key, and the model. Before you start, get an API key for the service
and [set up a project](#set-up-a-project).

### Step 1. Write the settings

Go to your project directory, the one that `reanalysis init` made. These commands
write the OpenCode settings and a file of shell settings, `env.sh`. They also
change `provider` and `plan_model` in `config.yaml`, and they add the service's
address and the name of its key there.

```bash
mkdir -p opencode_home/config/opencode
cat > opencode_home/config/opencode/opencode.json <<'JSON'
{
  "$schema": "https://opencode.ai/config.json",
  "model": "lumen/deepseek-v4.1-flash-1214",
  "enabled_providers": ["lumen"],
  "permissions": [
    {"action": "webfetch", "resource": "*", "effect": "deny"},
    {"action": "websearch", "resource": "*", "effect": "deny"},
    {"action": "question", "resource": "*", "effect": "deny"},
    {"action": "skill", "resource": "*", "effect": "deny"}
  ],
  "provider": {
    "lumen": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Lumen",
      "options": {
        "baseURL": "https://lumen.computes.illinois.edu/v1",
        "apiKey": "{env:LUMEN_API_KEY}"
      },
      "models": {
        "deepseek-v4.1-flash-1214": {
          "name": "deepseek-v4.1-flash-1214 via Lumen",
          "limit": {"context": 1048570, "output": 32768},
          "cost": {"input": 0.205284, "output": 0.811594},
          "tool_call": true,
          "reasoning": true
        }
      }
    }
  }
}
JSON
cat > env.sh <<'SH'
export XDG_CONFIG_HOME="$PWD/opencode_home/config"
export XDG_DATA_HOME="$PWD/opencode_home/data"
export XDG_STATE_HOME="$PWD/opencode_home/state"
export OPENCODE_DISABLE_CLAUDE_CODE=1
SH
sed -i.bak -e 's#provider: "openrouter"#provider: "lumen"\
  base_url: "https://lumen.computes.illinois.edu/v1"\
  api_key_env: "LUMEN_API_KEY"#' \
  -e 's#plan_model: .*#plan_model: "deepseek-v4.1-flash-1214"#' config.yaml
```

The three `XDG` lines in `env.sh` make OpenCode use the settings in this project
instead of your own. The `OPENCODE_DISABLE_CLAUDE_CODE` line matters if you use
Claude Code. If you leave that line out, every agent also reads your personal
instructions in `~/.claude/CLAUDE.md`.

The two `cost` numbers are Lumen's prices in dollars per million tokens. They
affect only the dollar amount that the tool reports for each run. Lumen's models
change over time. To list the current ones, type this after you enter your key in
step 2:

```bash
python -c "
import os, openai
client = openai.OpenAI(base_url='https://lumen.computes.illinois.edu/v1',
                       api_key=os.environ['LUMEN_API_KEY'])
for model in client.models.list(): print(model.id)"
```

### Step 2. Enter your key and check the settings

In a terminal where the virtual environment is active, go to your project
directory and run these commands. The second one waits for you to paste your key and
press Enter. It does not show the key or save it in your shell history.

```bash
source env.sh
read -rs LUMEN_API_KEY && export LUMEN_API_KEY
opencode models --standalone
```

The last command should print `lumen/deepseek-v4.1-flash-1214`.

### Step 3. Start with two runs

Do two runs first, to find out whether everything works. `--agent build` uses
OpenCode's standard agent.

```bash
reanalysis inventory
reanalysis run --n-runs 2 --workers 2 --standalone \
  --agent build --model lumen/deepseek-v4.1-flash-1214
```

The tool saves the comparison of the first run's code with the plan in
`ai_work/runs/run_0001/output/run_result.json`, under `plan_conformance`. If that
part of the file contains `"skipped": false`, a model compared the run's
code with the plan. `"conforms"` gives the model's answer.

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
