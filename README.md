# Agentic Reanalysis Tool

Estimate **researcher-decision uncertainty** in a pre-analysis plan.

You give the tool one pre-analysis plan and one raw dataset. The tool executes the
plan many times, independently, each time letting an AI analyst make its own
defensible choices wherever the plan is silent (missing-data handling, covariate
adjustment, standard errors, derived outcomes, ...). It then reports how the
estimated effect and the methodological choices vary across runs.

Runs are executed by [OpenCode](https://opencode.ai) agents, one isolated
workspace per run, so every run sees only the shared plan and data — never the
other runs.

> **New here?** The [Quickstart](#quickstart) takes you from `git clone` to a
> finished report. Everything is run from a terminal on macOS, Linux, or Windows.

## Contents

- [What it does](#what-it-does)
- [How it works](#how-it-works)
- [Requirements](#requirements)
- [Quickstart](#quickstart)
- [Install in detail](#install-in-detail)
- [Configure your model provider](#configure-your-model-provider)
- [Set up your analysis project](#set-up-your-analysis-project)
- [Run the analysis](#run-the-analysis)
- [Run on a shared server](#run-on-a-shared-server)
- [How a run works](#how-a-run-works)
- [Outputs](#outputs)
- [Stochasticity and plan fidelity](#stochasticity-and-plan-fidelity)
- [Cost, runtime, and scale](#cost-runtime-and-scale)
- [Troubleshooting and FAQ](#troubleshooting-and-faq)
- [Try the bundled example](#try-the-bundled-example)
- [Development](#development)
- [Security and scope](#security-and-scope)

## What it does

Given **one** pre-analysis plan and **one** raw dataset, the tool produces a
distribution of results rather than a single number:

- **N independent runs.** Each run is executed by a fresh OpenCode agent in its
  own workspace. Runs are intentionally non-deterministic, so they make different
  defensible choices.
- **Plan fidelity enforced.** Anything the plan states *explicitly* must be
  followed; an LLM auditor rejects runs whose code contradicts an explicit
  requirement. Anything the plan leaves *ambiguous, silent, or vague* is analyst
  discretion and is deliberately **not** validated.
- **A synthesis report.** Estimates are grouped by outcome and summarized
  (distributions, outliers, and the methodological choices behind them).

## How it works

```
                 plan (PDF/DOCX)          raw data (CSV/XLSX/Parquet)
                        │                          │
                        └──────────────┬───────────┘
                                       ▼
        ┌──────────────────────────────────────────────────┐
        │  reanalysis inventory   →  deterministic profile  │
        │  reanalysis run         →  N isolated workspaces  │
        │      each workspace: one OpenCode agent session   │
        │      → output/results.json (+ code, decisions)    │
        │  reanalysis synthesize  →  summary + report       │
        └──────────────────────────────────────────────────┘
```

The Python package owns orchestration, validation, and synthesis. **OpenCode is
the execution harness**: the Python tool simply launches `opencode run` once per
run workspace. Any provider OpenCode can talk to can drive the analysts.

## Requirements

| Requirement | Notes |
|---|---|
| **Python 3.14+** | See [Getting Python 3.14](#getting-python-314). |
| **[OpenCode CLI](https://opencode.ai/docs)** on your `PATH` | See [Installing OpenCode](#installing-opencode). |
| **A model provider + API key** | OpenRouter works out of the box; OpenAI, Groq, Azure, or a local server also work (see [Configure your model provider](#configure-your-model-provider)). |
| **Git** | To clone the repo. |

### Getting Python 3.14

3.14 is newer than the Python most systems ship with, so you may need to install
it explicitly:

- **`uv`** (any OS): `uv python install 3.14`
- **`pyenv`** (macOS/Linux): `pyenv install 3.14.0 && pyenv local 3.14.0`
- **conda** (any OS): `conda create -n reanalysis python=3.14 && conda activate reanalysis`
- **python.org** (Windows): download the 3.14 installer and check "Add to PATH".

> If your platform lacks prebuilt wheels for a dependency on 3.14, `pip` may try
> to build it from source (which needs a C compiler). Using `uv` or conda usually
> avoids this.

### Installing OpenCode

On macOS or Linux, this command installs OpenCode in `~/.opencode/bin`, inside your
home directory, so you do not need administrator rights:

```bash
curl -fsSL https://opencode.ai/install | bash
```

Open a new terminal afterwards, so that your shell finds the program. On a Mac with
[Homebrew](https://brew.sh), `brew install opencode` also works. On Windows, follow
the [OpenCode installation page](https://opencode.ai/docs).

Then check the version. The tool was written for OpenCode version 2, so the command
should print a number that begins with 2, such as `2.7.0`:

```bash
opencode --version
```

## Quickstart

A complete path from clone to report. The only commands that differ by OS are the
environment activation and the environment variable export — both variants are shown.

```bash
# 1. Clone
git clone https://github.com/<owner>/agentic-reanalysis-tool.git
cd agentic-reanalysis-tool

# 2. Create and activate an isolated environment
python3 -m venv .venv
source .venv/bin/activate                 # macOS/Linux
# .venv\Scripts\Activate.ps1              # Windows PowerShell
# .venv\Scripts\activate.bat              # Windows cmd.exe

# 3. Install the package (editable)
pip install -e .

# 4. Make your provider key available
export OPENROUTER_API_KEY="sk-or-..."     # macOS/Linux
# $env:OPENROUTER_API_KEY="sk-or-..."     # Windows PowerShell
# set OPENROUTER_API_KEY=sk-or-...        # Windows cmd.exe

# 5. Scaffold a new analysis project (creates config.yaml, opencode.json, folders)
reanalysis init --path ~/my_project

# 6. Add your inputs
#    ~/my_project/input/analysis_plan/   <- put your plan PDF or DOCX here
#    ~/my_project/input/raw_data/        <- put your data (CSV/XLSX/Parquet) here

# 7. Run the whole pipeline
cd ~/my_project
reanalysis run-all --n-runs 6 --workers 4
```

When it finishes, read `ai_work/synthesis/final_report.md`.

## Install in detail

Clone the repository, then install it into an isolated environment. Any of these
work; pick the one you already use.

**venv (built in)**

```bash
python3 -m venv .venv
source .venv/bin/activate          # macOS/Linux
# .venv\Scripts\Activate.ps1       # Windows PowerShell
pip install -e .
```

**uv**

```bash
uv venv --python 3.14
source .venv/bin/activate          # macOS/Linux
uv pip install -e .
```

**conda**

```bash
conda create -n reanalysis python=3.14 -y
conda activate reanalysis
pip install -e .
```

**Dev container / VS Code** — a Python 3.14 environment is enough; run
`pip install -e .` inside it.

Verify the install:

```bash
reanalysis --version
```

## Configure your model provider

There are **two** configuration surfaces, and they do different jobs:

| Surface | File | What it controls |
|---|---|---|
| OpenCode agent | `opencode.json` | **Which model runs the analysts.** OpenCode's own config, using `provider/model` strings. |
| Tool LLM calls | `config.yaml` → `llm` | The tool's *own* OpenAI-compatible calls: canonical spec extraction and plan-fidelity conformance. |

`reanalysis init` writes a working `opencode.json` for you; the bundled
`opencode.example.json` is the same thing, for reference. Edit the model strings
to match your provider.

### OpenCode agent model (`opencode.json`)

```json
{
  "$schema": "https://opencode.ai/config.json",
  "model": "openrouter/deepseek/deepseek-v4.1-flash",
  "default_agent": "AgentManager",
  "agents": {
    "AgentManager": {
      "mode": "primary",
      "model": "openrouter/deepseek/deepseek-v4.1-flash",
      "permissions": [
        { "action": "edit", "resource": "*", "effect": "allow" },
        { "action": "shell", "resource": "*", "effect": "allow" }
      ]
    }
  }
}
```

- The model string always has the form `provider/model-id`. The `provider` part
  must be a provider OpenCode knows about.
- You can override the model for a single invocation with `--model`, e.g.
  `reanalysis run --model openai/gpt-4o`.
- The default agent is `AgentManager`; pass `--agent <name>` to use another.

### Tool LLM calls (`config.yaml` → `llm`)

```yaml
llm:
  provider: "openrouter"                       # OpenCode provider id (sets sampling temperature)
  base_url: "https://openrouter.ai/api/v1"     # any OpenAI-compatible endpoint
  api_key_env: "OPENROUTER_API_KEY"            # env var the key is read from
  plan_model: "deepseek/deepseek-v4.1-flash"   # model for the tool's own calls
  temperature: 0.7
```

_(Abbreviated; the full field list is in the [config reference](#configyaml-reference) below.)_

- **`base_url`** and **`api_key_env`** make the tool's auxiliary calls work with
  any OpenAI-compatible provider. The defaults reproduce OpenRouter.
- **`provider`** must match the OpenCode provider id so the run-scoped sampling
  temperature is applied (otherwise temperature silently has no effect).
- These auxiliary calls use **structured JSON output**, so the endpoint must
  support `response_format: json_schema` (OpenRouter, OpenAI, Groq, and most
  local servers do). If a call fails, spec extraction falls back to the raw plan
  text and conformance is skipped — runs still execute.

### Provider examples

| Provider | `opencode.json` model | `config.yaml` `base_url` | `config.yaml` `api_key_env` |
|---|---|---|---|
| OpenRouter | `openrouter/deepseek/deepseek-v4.1-flash` | `https://openrouter.ai/api/v1` | `OPENROUTER_API_KEY` |
| OpenAI | `openai/gpt-4o` | `https://api.openai.com/v1` | `OPENAI_API_KEY` |
| Groq | `groq/llama-3.3-70b-versatile` | `https://api.groq.com/openai/v1` | `GROQ_API_KEY` |
| Ollama (local) | `ollama/llama3.1` | `http://localhost:11434/v1` | `OLLAMA_API_KEY` |
| vLLM / LM Studio | `openai/<served-model>` | `http://localhost:8000/v1` | `OPENAI_API_KEY` |
| Lumen (NCSA / Illinois) | `lumen/<model-id>` | `https://lumen.computes.illinois.edu/v1` | `LUMEN_API_KEY` |

(There is no universal model name — use the exact id your provider exposes.)

### Lumen (NCSA / University of Illinois)

[Lumen](https://lumen.ncsa.illinois.edu) is NCSA's OpenAI-compatible LLM gateway —
reachable as `lumen.computes.illinois.edu` (also `llm.ncsa.illinois.edu`). It plugs
into both configuration surfaces above. Access normally requires an issued API key
**and** the university network (VPN or a campus host); from off-network the endpoint
does not respond.

**1. `opencode.json` — the agent model (OpenCode V2 shape):**

```jsonc
{
  "$schema": "https://opencode.ai/config.json",
  "providers": {
    "lumen": {
      "name": "Lumen",
      "env": ["LUMEN_API_KEY"],
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": {
        "baseURL": "https://lumen.computes.illinois.edu/v1"
      },
      "models": {
        "MODEL_ID": { "name": "Model via Lumen" }
      }
    }
  }
}
```

- Replace `MODEL_ID` with an id Lumen serves; you reference it as `lumen/MODEL_ID`.
  If the upstream id differs from the alias, add `"modelID": "<upstream-id>"` to it.
- Make it the default with a top-level `"model": "lumen/MODEL_ID"`, or pass
  `--model lumen/MODEL_ID` per run.
- If Lumen exposes `GET /v1/models`, you can skip the explicit `models` map and add
  `"discovery": { "format": "openai" }` to the provider instead.

**2. `config.yaml` — the tool's own calls:**

```yaml
llm:
  provider: "lumen"
  base_url: "https://lumen.computes.illinois.edu/v1"
  api_key_env: "LUMEN_API_KEY"
  plan_model: "MODEL_ID"
```

**3. Verify before running a batch.** With your key exported, check each layer in
order — this isolates authentication from the tool itself:

```bash
export LUMEN_API_KEY="..."
BASE="https://lumen.computes.illinois.edu/v1"

# (a) reachability + auth + model inventory
curl -sS -H "Authorization: Bearer $LUMEN_API_KEY" "$BASE/models" | head

# (b) a plain chat completion
curl -sS -X POST "$BASE/chat/completions" \
  -H "Authorization: Bearer $LUMEN_API_KEY" -H "Content-Type: application/json" \
  -d '{"model":"MODEL_ID","messages":[{"role":"user","content":"ping"}],"max_tokens":5}'

# (c) structured output — the tool's spec extractor depends on this
curl -sS -X POST "$BASE/chat/completions" \
  -H "Authorization: Bearer $LUMEN_API_KEY" -H "Content-Type: application/json" \
  -d '{"model":"MODEL_ID","messages":[{"role":"user","content":"Return a JSON object with ok set to true."}],
       "response_format":{"type":"json_schema","json_schema":{"name":"ping","schema":{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]}}}}'
```

How to read the results:

- **(a)** `HTTP 200` and a JSON `data` array of model ids → the endpoint and key
  work; pick one of those ids for `MODEL_ID`.
- **(b)** a JSON `choices[0].message` → basic chat works.
- **(c)** valid JSON in `choices[0].message.content` → structured output works.
- If **(a)/(b)** pass but **(c)** fails, the tool still runs: spec extraction falls
  back to the raw plan text and the conformance audit is skipped.
- If all three **time out**, you're off the required network — connect to the
  university VPN (or run on a campus host) and retry.

Then run `reanalysis validate-config`, followed by a small batch to confirm:
`reanalysis run --n-runs 2 --workers 2`.

### Never hard-code keys

Export the key in your shell, or copy `.env.example` to `.env`, fill it in, and
load it before running:

```bash
set -a && source .env && set +a           # macOS/Linux
# PowerShell: $env:OPENROUTER_API_KEY = "sk-or-..."
```

`.env` is git-ignored; `.env.example` is the template.

## Set up your analysis project

```bash
reanalysis init --path /path/to/my_project
cd /path/to/my_project
```

This creates:

```
my_project/
├── config.yaml            # project settings (see the reference below)
├── opencode.json          # agent/model config (edit the model to match your provider)
└── input/
    ├── analysis_plan/     # put your plan PDF or DOCX here
    ├── raw_data/          # put your data (CSV/XLSX/Parquet) here
    └── metadata/          # optional
```

**Inputs**

- **Analysis plan:** one `.pdf` or `.docx` file in `input/analysis_plan/`.
- **Raw data:** one or more `.csv`, `.xlsx`/`.xls`, or `.parquet` files in
  `input/raw_data/`.

Then edit `config.yaml` for your run (number of runs, model, temperature).

### `config.yaml` reference

```yaml
schema_version: "1.0"
project_name: "my_project"

input:
  analysis_plan_dir: "./input/analysis_plan"
  raw_data_dir: "./input/raw_data"
  metadata_dir: "./input/metadata"

output:
  ai_work_dir: "./ai_work"          # all generated artifacts land here
  run_isolation: true

researcher_simulation:
  mode: "archetype_stochastic"
  number_of_runs: 6                 # default number of independent runs
  archetype_sampling:
    mode: "equal_allocation"
  force_diversity: false
  blind_runs: true

llm:
  provider: "openrouter"                       # OpenCode provider id (temperature plumbing)
  base_url: "https://openrouter.ai/api/v1"     # provider connection for the tool's own calls
  api_key_env: "OPENROUTER_API_KEY"
  plan_model: "upstage/solar-mini-4-5"         # model for the tool's own calls
  code_model: "qwen/qwen3-coder-30b-a3b-instruct"
  debug_model: "deepseek/deepseek-v4.1-flash-1017"
  temperature: 0.7                             # analyst sampling temperature
  max_tokens: 4096

execution:
  timeout_seconds: 30
  debug_retries: 2
  security_scan: true               # AST-scan generated code for dangerous operations

validation:
  reject_plan_contradictions: true
  reject_forbidden_file_access: true
  reject_missing_primary_outcome_mapping: true
  reject_empty_analytic_sample: true
  reject_incompatible_model: true
```

The most important knobs:

| Field | Meaning |
|---|---|
| `researcher_simulation.number_of_runs` | Default number of independent runs (`--n-runs` overrides). |
| `llm.temperature` | Analyst sampling temperature. `0` → identical runs; non-zero → variation. |
| `llm.base_url` / `llm.api_key_env` | Provider connection for the tool's own LLM calls. |
| `llm.plan_model` | Model for spec extraction / conformance. |
| `output.ai_work_dir` | Where run workspaces and the synthesis report are written. |

## Run the analysis

All commands auto-discover `config.yaml` from the current directory, or accept an
explicit path (e.g. `reanalysis run /path/to/config.yaml`).

```bash
# Full pipeline: inventory -> run -> synthesize
reanalysis run-all --n-runs 6 --workers 4

# Or stage by stage:
reanalysis inventory          # deterministic data profile
reanalysis run --n-runs 6     # execute N isolated agent runs
reanalysis synthesize         # aggregate into a report
```

Validate your config/inputs first if you like:

```bash
reanalysis validate-config
```

### `run` / `run-all` options

| Option | Meaning |
|---|---|
| `--n-runs` | Number of independent runs (overrides `config.yaml`). |
| `--workers` | Parallel agent sessions (default `4`). |
| `--agent` | OpenCode agent name to run each analysis (default `AgentManager`). |
| `--model` | OpenCode model override, e.g. `openrouter/deepseek/deepseek-v4.1-flash`. |
| `--run-timeout` | Wall-clock budget per agent session, in seconds (default `1800`). |
| `--temperature` | Analyst sampling temperature (default: `llm.temperature`). |
| `--conformance` / `--no-conformance` | Reject runs whose code contradicts an explicit plan requirement (default: on). |
| `--standalone` / `--shared` | `--shared` (default) uses one OpenCode server for all runs (lower memory); `--standalone` gives each run its own private server. |

### Stage order is enforced

A small state machine gates the stages, so you cannot run them out of order:

```
UNINITIALIZED → DATA_INVENTORIED → RUNS_COMPLETE → SYNTHESIZED
   inventory        run                synthesize
```

To start over, delete the generated `ai_work/` directory and re-run.

## Run on a shared server

The tool also works on a Linux server where you can write only to your home
directory, such as a university cluster. Nothing in the installation needs
administrator rights when you install Python with `uv` and OpenCode with the `curl`
command in [Installing OpenCode](#installing-opencode). The installed files take
about 1 GB, so check your quota first.

The server must be able to reach your model provider. This command tests the
connection to OpenRouter without a key. For another provider, put its address in
place of OpenRouter's. `200` means that the provider answered. `000` means that the
server cannot reach it.

```bash
curl -s -o /dev/null -m 15 -w '%{http_code}\n' https://openrouter.ai/api/v1/models
```

The model provider does most of the computing, so the runs need little from the
server itself. If the server does not use Slurm or another job scheduler, type
`nohup` in front of the command and `&` after it. The runs then continue after you
log out, and `run.log` holds what the tool would have printed:

```bash
nohup reanalysis run-all --n-runs 6 --workers 4 > run.log 2>&1 &
```

On a Slurm cluster, put the `reanalysis` command in a job script instead. First use
`srun` to run the connection test on a compute node, because some clusters let only
the login nodes reach the internet.

## How a run works

For each run the orchestrator creates an isolated workspace and hands it to an
OpenCode agent:

```
ai_work/runs/run_0001/
├── TASK.md                 # the per-run instructions
├── plan_text.md            # the analysis plan, verbatim (shared)
├── input/raw_data/         # symlinks to the shared raw data
├── work/
│   ├── compact_schema.json # deterministic column metadata (shared)
│   ├── analysis_spec.json  # optional canonical spec (advisory, best-effort)
│   └── DECISIONS.md        # the agent's documented choices
└── output/
    ├── results.json        # normalized results (consumed by synthesis)
    ├── generated_code.py   # the executed analysis script
    └── opencode_*.txt      # agent stdout/stderr
```

## Outputs

| Path | Description |
|---|---|
| `ai_work/synthesis/summary.json` | Machine-readable aggregates (per-outcome distributions, decision patterns, cost/usage). |
| `ai_work/synthesis/final_report.md` | Human-readable report with histograms, outliers, and rejection reasons. |
| `ai_work/runs/run_XXXX/` | Per-run artifacts (code, decisions, logs). |
| `ai_work/data_inventory.json` | Deterministic data profile from the `inventory` stage. |

## Stochasticity and plan fidelity

Runs are intentionally **non-deterministic**. The analyst samples at a non-zero
temperature (`llm.temperature`, default `0.7`), so independent runs make different
defensible choices — the variation is the signal, not noise. Set
`--temperature 0` if you want to isolate infrastructure behavior.

The analysis plan is the source of truth:

- Anything the plan states **explicitly** must be followed. A plan-fidelity
  auditor rejects any run whose code contradicts an explicit requirement.
- Anything the plan leaves **ambiguous, silent, or vague** is analyst discretion.
  Those choices are recorded in `work/DECISIONS.md` and `decision_notes`, and are
  deliberately **not** validated.

The optional `work/analysis_spec.json` is an advisory reading produced by a
deterministic extractor; it is not binding, and the analyst may deviate from it
wherever the plan is silent.

## Cost, runtime, and scale

- Cost and token usage are captured per run and aggregated into
  `summary.json` (`total_llm_usage`) and the report.
- Each run is one agent session; wall-clock is dominated by the model. Raise
  `--workers` to run more in parallel (subject to provider rate limits and local
  memory), and lower `--run-timeout` to bound slow sessions.
- Start small (`--n-runs 3`) to validate your setup and estimate cost before
  scaling up.

## Troubleshooting and FAQ

**`opencode: command not found`** — install the OpenCode CLI and confirm
`opencode --version` works in the same shell before running `reanalysis`.

**`No config file specified and no config.yaml found`** — run from inside your
project directory, or pass the path explicitly:
`reanalysis run /path/to/config.yaml`.

**Runs finish but `results.json` is missing / empty** — usually the agent could
not authenticate or the agent name doesn't exist. Check
`ai_work/runs/run_XXXX/output/opencode_stderr.txt`, confirm your key is exported,
and confirm the agent in `opencode.json` matches `--agent` (default
`AgentManager`).

**`Expected state ... but current state is ...`** — the stages were run out of
order. Delete `ai_work/` and start from `inventory`.

**Python version errors during install** — you're not on 3.14. See
[Getting Python 3.14](#getting-python-314).

**Provider auth / model-not-found errors** — the model id doesn't exist for your
provider. Use the exact id your provider exposes and make sure the `provider`
prefix matches OpenCode's provider id.

**Conformance always "skipped"** — the tool couldn't reach an LLM for the audit
(no key, or the endpoint lacks JSON-schema support). Runs still execute; set
`--no-conformance` to silence the check.

**Behind a corporate proxy/firewall** — set `HTTPS_PROXY`/`HTTP_PROXY` in your
environment; both the tool and OpenCode honor standard proxy variables.

## Try the bundled example

The repo ships a small example. From the repository root:

```bash
cd examples/nycha_attempt2
cp ../../opencode.example.json opencode.json     # if you haven't already
reanalysis run-all
```

(If your provider isn't OpenRouter, edit both `opencode.json` and `config.yaml`
first.)

## Development

```bash
ruff check --fix
pytest
```

Source modules live in `src/reanalysis_tool/`.

## Security and scope

- Generated analysis code is scanned for dangerous operations
  (`security_scanner.py`) and results are schema-validated
  (`result_validator.py`) before a run is accepted.
- Failed runs are recorded, not hidden: synthesis reports the acceptance rate and
  rejection reasons.
- Agents execute LLM-generated Python and shell commands. Run workspaces are
  isolated by directory, but this is **not** an OS sandbox — run the tool in an
  environment you are comfortable giving that access to.
- This is a single-user research tool. It is not a multi-tenant service.

## License

MIT — see [LICENSE](LICENSE).
