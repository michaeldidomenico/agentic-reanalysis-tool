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

You type the commands below in a Unix command line. On a Mac, the Terminal app gives
you one. On Linux, any terminal does. Windows has no Unix command line of its own, so
on Windows you first install Ubuntu Linux inside Windows. The Windows part below says
how.

Before you install the tool you need three programs: [uv](https://docs.astral.sh/uv/),
OpenCode, and git. uv installs the Python packages, and it downloads Python 3.14 if
you do not have it. Do the part below for your computer. Then do
[Install the tool](#install-the-tool).

### macOS

If you use [Homebrew](https://brew.sh), this command installs all three programs:

```bash
brew install uv opencode git
```

If you do not use Homebrew, type the two `curl` commands in the Linux part below.
They work on a Mac too. Then type `git --version`. If your Mac has no git, a window
offers to install Apple's command line developer tools, which include git.

### Linux

These two commands install uv and OpenCode. They put both in your home directory, so
you do not need administrator rights. The second command puts OpenCode in
`~/.opencode/bin`.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
curl -fsSL https://opencode.ai/install | bash
```

Most Linux computers already have git and `curl`. Afterwards, open a new terminal, so
that your shell finds both programs.

### Windows

Nobody has tested the tool in PowerShell or in the Windows Command Prompt. The
commands in this file do not work there. Use the Windows Subsystem for Linux (WSL),
which runs Ubuntu Linux inside Windows. It needs Windows 11, or Windows 10 version
2004 or later.

1. Open PowerShell as administrator and type the command below. Then restart the
   computer.

   ```powershell
   wsl --install
   ```

2. Open Ubuntu from the Start menu. The first time, it asks you to choose a username
   and a password. The window that opens is a Linux terminal. Type every other
   command in this file there, not in PowerShell.

3. In the Ubuntu terminal, make sure that git and `curl` are installed. Then do the
   Linux part above.

   ```bash
   sudo apt update && sudo apt install -y git curl
   ```

Keep the tool and your projects in your Ubuntu home directory, which is where the
Ubuntu terminal starts. Microsoft's documentation says that Linux programs read and
write files there faster than files on the Windows drive, which Ubuntu shows as
`/mnt/c`. To copy a plan or a data file from Windows, type `explorer.exe .` in the
Ubuntu terminal. The Windows File Explorer then opens the directory that you are in.

If you use VS Code, install its WSL extension in Windows. Then type `code .` in the
Ubuntu terminal. VS Code opens that directory, and its terminal is an Ubuntu
terminal.

### Install the tool

1. Download the tool and install it into a virtual environment. This is a folder,
   `.venv`, that keeps the tool's Python packages apart from any others you have.

   ```bash
   git clone https://github.com/michaeldidomenico/agentic-reanalysis-tool.git
   cd agentic-reanalysis-tool
   git switch opencode-implementation   # skip this once the branch is merged into main
   uv venv --python 3.14 .venv
   source .venv/bin/activate
   uv pip install -e .
   ```

2. Check the installation. The first command prints the version of OpenCode, such as
   `2.7.0`. The tool was written for version 2, which is the version that the commands
   above install. The second command prints a list of commands.

   ```bash
   opencode --version
   reanalysis --help
   ```

Each time you open a new terminal, go to this directory and type
`source .venv/bin/activate`. Until you do, the shell will not find `reanalysis`.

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

The default agent, `AgentManager`, is defined in a separate OpenCode setup that is
not part of this repository. If you do not have that setup, use OpenCode's standard
agent, `build`, which can write files and run code. To use it, add `--agent build`
when you type `reanalysis run` or `reanalysis run-all`.

Useful `run` options:

| Option | Meaning |
|---|---|
| `--n-runs` | Number of independent runs (overrides `config.yaml`) |
| `--workers` | Parallel agent sessions |
| `--agent` | OpenCode agent to run each analysis (default `AgentManager`) |
| `--model` | OpenCode model override, e.g. `openrouter/deepseek/deepseek-v4.1-flash` |
| `--standalone` | Start a separate OpenCode server for each run |
| `--run-timeout` | Wall-clock budget per agent session, seconds |
| `--temperature` | Analyst sampling temperature (default: `llm.temperature` in `config.yaml`) |
| `--conformance` / `--no-conformance` | Reject runs whose code contradicts an explicit plan requirement (default: on) |

## Run on a shared server

The installation above also works on a Linux server where you can write only to your
home directory. The installed files take 1 to 1.5 GB, and there are about 40,000 of
them, so check your quota first.

The server must be able to reach the model service. This command tests the
connection to OpenRouter without a key. `200` means that OpenRouter answered. `000`
means that the server cannot reach OpenRouter.

```bash
curl -s -o /dev/null -m 15 -w '%{http_code}\n' https://openrouter.ai/api/v1/models
```

The model service does most of the computing, so the runs need little from the server
itself. If the server does not use Slurm or another job scheduler, type `nohup` in
front of the command. The runs then continue after you log out:

```bash
nohup reanalysis run --n-runs 2 --workers 2 --standalone \
  --agent build --model openrouter/deepseek/deepseek-v4.1-flash > run.log 2>&1 &
```

On a Slurm cluster, put the `reanalysis run` command in a job script instead. First
use `srun` to run the connection test on a compute node, because some clusters let
only the login nodes reach the internet.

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
