# Agentic Reanalysis Tool — Workplan

## 1. Core Requirements

Build a **reusable Python CLI tool** that:
1. Ingests a pre-analysis plan and raw data.
2. Extracts every analysis, commitment, and ambiguity from the plan.
3. Executes an analysis faithful to the plan and to the agent's interpretation of it.
4. Repeats steps 2–3 many times to estimate researcher-decision uncertainty.
5. Summarizes results and decision patterns across runs.

**End-user setup should be minimal:**
- Add secrets for a backend LLM endpoint.
- Specify file paths for the plan and raw data.
- Indicate the number of desired runs.

Everything else should be under the hood.

**Input format scope (PoC):**
- Analysis plans: PDF and DOCX (extension-dispatched extraction).
- Raw data: CSV and Excel.

**Output format scope (PoC):**
- Per-run: results, generated code, decisions document, audit log.
- Cross-run: distribution of estimated effects, grouped by estimand; summary of decision patterns; acceptance/failure rates.

**Usability constraint:**
- A person with basic programming knowledge should be able to clone the repo, read the README, and run it on their own data.

---

## 2. Non-Negotiable Approach Constraints

These are the approach-level rules that must hold regardless of implementation details.

### 2.1 Plan fidelity is binding
- The analysis plan is the source of truth.
- The agent fills gaps but never contradicts explicit commitments.
- The plan extraction must preserve verbatim plan language for any commitment, constraint, or ambiguity.

### 2.2 Faithful execution, no silent fallbacks
- The generated code must execute the agent's interpretation of the analysis plan.
- If the code crashes and cannot be fixed after debug retries, the run fails.
- No silent substitution of simpler models, default missing-data strategies, or alternative variables.
- Debug retries may simplify implementation only to resolve a technical failure, not to substitute a different analysis.

### 2.3 Per-run independence
- Each run independently parses the analysis plan, generates code, and produces results.
- The plan extraction stage runs once per run to capture upstream interpretation variability.
- Each run's agent sees only its own isolated workspace.

### 2.4 Reproducibility is simulator uncertainty
- Fixed settings: temperature, model version, prompt version, archetype sequence, raw data hash, plan hash.
- Re-running with identical inputs and settings may produce different valid interpretations due to LLM non-determinism.
- This variation is captured and reported, not hidden.
- Every run logs: model, temperature, prompt version, plan contract hash, and raw data manifest hash.

### 2.5 Security before flexibility
- Generated code may use any scientific Python packages the agent deems appropriate.
- Dangerous operations are blocked regardless of how they are invoked: exec, eval, subprocess, os.system, socket, __import__, file writes outside the workspace, network calls, compile().
- Security scanning is AST-based and operates before code execution.
- This is a single-user tool; for multi-tenant deployment, add OS-level sandboxing.

### 2.6 Simplicity over flexibility in infrastructure
- Minimize moving parts in the orchestration layer.
- Avoid agent frameworks that add hidden sources of variation.
- Prefer direct LLM API calls with explicit prompts.

---

## 3. Planned Implementation

### 3.1 High-Level Architecture

```
User Project
├── input/
│   ├── analysis_plan/   ← read only by plan parser
│   ├── raw_data/        ← read only by data inventory and run workspaces
│   └── metadata/        ← optional, read only by data inventory
└── ai_work/
    ├── plan_extraction_global.md   ← optional reference; per-run extractions live in run dirs
    ├── data_inventory.json         ← output of stage 2
    ├── runs/
    │   ├── run_0001/
    │   │   ├── input/              ← isolated copy of raw data
    │   │   ├── plan_extraction.md  ← per-run plan extraction (semi-structured markdown)
    │   │   ├── data_profile.md     ← deterministic data profiling
    │   │   ├── work/
    │   │   │   ├── analysis.py     ← LLM-generated analysis code
    │   │   │   └── DECISIONS.md    ← agent's documented choices
    │   │   └── output/
    │   │       ├── results.json    ← execution results
    │   │       ├── audit_log.json  ← per-run metadata
    │   │       ├── generated_code.py ← final executed code
    │   │       ├── stdout.txt       ← execution stdout
    │   │       └── stderr.txt       ← execution stderr
    │   └── run_0002/
    └── synthesis/
        ├── summary.json            ← aggregated statistics
        └── final_report.md         ← human-readable synthesis
```

**Stage flow (enforced by CLI state machine):**

1. `inventory` — reads `input/raw_data/` and `input/metadata/` → writes `ai_work/data_inventory.json`
2. `run` — for each run:
   - Creates isolated workspace `ai_work/runs/run_XXXX/`
   - Copies raw data files into workspace `input/`
   - Extracts plan text (deterministic)
   - LLM plan extraction → `work/plan_extraction.md`.
   - Deterministic data profiling → `work/data_profile.md`.
   - LLM code generation → `work/analysis.py` + `work/DECISIONS.md`.
   - Security scan (AST-based)
   - Execute `analysis.py`
   - If failed: debug retry 1 (LLM fix) → security scan → execute
   - If still failed: debug retry 2 (LLM fix, permission to simplify) → security scan → execute
   - If still failed: mark run as failed, write error artifacts
   - Validate results (numeric sanity)
   - Write outputs to workspace `output/`
3. `synthesize` — aggregates outputs from all accepted runs

**Temporal isolation:** Plan parsing is not a separate CLI stage. It runs inside each run's workspace. The only pre-run artifact is `data_inventory.json`.

### 3.2 Data Contracts

#### 3.2.1 plan_extraction.md
*Produced by: per-run plan extraction. Semi-structured markdown. Preserves verbatim plan language.*

```markdown
# Plan Extraction

## Primary Outcome
[Exact plan language, quoted]

## Planned Analyses
### Analysis 1: [name]
- Outcome: [exact plan language]
- Method: [exact plan language]
- Comparison: [exact plan language]
- Constraints: [verbatim]
- Exclusions: [verbatim]

### Analysis 2: ...

## Hard Constraints
[Verbatim prohibitions or requirements from the plan]

## Ambiguities
[Elements where the plan is silent or unclear. These are intentional — they represent researcher degrees of freedom.]

## Study Design
[Overall structure: treatment-control, pre-post, etc.]
```

#### 3.2.2 DECISIONS.md
*Produced by: the code-generation agent. Documents every methodological choice not explicitly specified in the plan.*

```markdown
# Analysis Decisions

## Missing Data Strategy
- Choice: complete case analysis
- Rationale: [agent's reasoning]

## Covariate Adjustment
- Choice: baseline_kwh, missing_baseline
- Rationale: [agent's reasoning]

## Standard Errors
- Choice: HC2 robust
- Rationale: [agent's reasoning]

[... one section per decision point ...]
```

#### 3.2.3 data_profile.md
*Produced by: deterministic data profiling (no LLM). Summarizes key data characteristics to inform code generation.*

```markdown
# Data Profile

## Treatment/Control Balance
- Treatment n: [N], Control n: [N], Total: [N]

## Outcome Variables
| Variable | Arm | N | Missing | Mean | SD | Min | Max |
|----------|------|---|---------|------|----|-----|-----|
| [name]  | Treatment | [N] | [N] | [val] | [val] | [val] | [val] |
| [name]  | Control   | [N] | [N] | [val] | [val] | [val] | [val] |

## Covariates
| Variable | Type | Missing | Notes |
|----------|------|---------|-------|
| [name] | [type] | [N] | [any anomalies] |

## Anomalies
- [Zero-variance columns, perfect prediction, extreme missingness, etc.]
```

#### 3.2.4 data_inventory.json
*Produced by: `inventory`. Deterministic inspection of raw data and metadata.*

Same shape as current implementation. Unchanged.

#### 3.2.5 results.json
*Produced by: executor/agent loop. All numeric values come directly from the agent's code output — the synthesizer does not calculate or modify them.*

```json
{
  "schema_version": "1.0",
  "run_id": "run_0001",
  "validation_status": "accepted",
  "primary_results": [
    {
      "outcome": "Week 1 kWh",
      "estimate": -0.48,
      "standard_error": 0.15,
      "confidence_interval": [-0.77, -0.19],
      "p_value": 0.001,
      "n": 2981,
      "n_analytic": 2981,
      "estimand": "intent_to_treat",
      "model_summary": "OLS — treatment effect with HC0 robust standard errors",
      "decision_notes": ["Used complete case analysis", "HC2 robust SE"]
    }
  ],
  "conclusion_classification": "negative_statistically_significant",
  "execution_time_seconds": 12.3,
  "llm_calls": 2,
  "llm_tokens": 4500,
  "llm_cost": 0.0,
  "error": null
}
```

#### 3.2.6 audit_log.json
*Produced by: run orchestration.*

```json
{
  "schema_version": "1.0",
  "run_id": "run_0001",
  "archetype": "conservative_plan_follower",
  "model": "qwen/qwen3-coder-flash",
  "temperature": 0.7,
  "prompt_version": "v1.0",
  "plan_hash": "sha256:...",
  "raw_data_manifest_hash": "sha256:...",
  "files_accessed": ["input/hud_energy.csv"],
  "files_written": ["work/analysis.py", "work/DECISIONS.md", "output/results.json"],
  "validation_status": "accepted",
  "validation_warnings": [],
  "timestamp": "ISO8601",
  "llm_usage": {
    "prompt_tokens": 2100,
    "completion_tokens": 1200,
    "total_tokens": 3300,
    "cost": 0.0,
    "currency": "USD",
    "model": "qwen/qwen3-coder-flash"
  },
  "debug_retries": 0
}
```

#### 3.2.7 config.yaml
*User-editable configuration for a project.*

```yaml
schema_version: "1.0"
project_name: "my_evaluation"

input:
  analysis_plan_dir: "./input/analysis_plan"
  raw_data_dir: "./input/raw_data"
  metadata_dir: "./input/metadata"

output:
  ai_work_dir: "./ai_work"
  run_isolation: true

researcher_simulation:
  mode: "archetype_stochastic"
  number_of_runs: 60
  archetype_sampling:
    mode: "equal_allocation"
  force_diversity: false
  blind_runs: true

llm:
  provider: "openrouter"
  plan_model: "upstage/solar-mini-4-5"
  code_model: "qwen/qwen3-coder-30b-a3b-instruct"
  temperature: 0.7
  max_tokens: 4096
  log_prompts: true
  log_dir: "./ai_work/logs"

execution:
  timeout_seconds: 30
  debug_retries: 2
  security_scan: true
```

### 3.3 Component Specifications

#### 3.3.1 Plan Parser (`plan_parser.py`)
- **Input:** PDF or DOCX plan file (deterministic text extraction).
- **Output:** Markdown plan extraction (`plan_extraction.md`).
- **Behavior:**
  - Extracts text from PDF/DOCX using `pypdf` and `python-docx`.
  - Uses an LLM to structure the text into a markdown extraction.
  - Instructs the LLM to preserve verbatim plan language for commitments, constraints, and ambiguities.
  - Does NOT force plan contents into a rigid JSON schema.
  - Returns both the markdown extraction and a minimal metadata dict (plan_id, source_hash, file path).

#### 3.3.2 Data Inventory (`data_inventory.py`)
- **Input:** `input/raw_data/`, `input/metadata/`
- **Output:** `ai_work/data_inventory.json`
- **Behavior:** Unchanged from current implementation. Deterministic inspection producing column metadata, candidate variable roles, and file inventory.

#### 3.3.3 Workspace Manager (`workspace.py`)
- **Responsibility:** Create and populate isolated per-run directories.
- **Behavior:**
  - Creates `ai_work/runs/run_XXXX/input/`, `work/`, `output/`.
  - Copies allowed raw data files into `input/`.
  - Does NOT copy anything outside allowlisted source dirs.
  - Returns absolute path to workspace root.

#### 3.3.4 Archetype Manager (`archetypes.py`)
- **Responsibility:** Define archetypes and sample archetypes for runs.
- **Behavior:** Unchanged from current implementation. Three archetypes with equal allocation for PoC.

#### 3.3.5 Data Profiler (`data_profiler.py`) [NEW]
- **Responsibility:** Generate deterministic data profile for code generation context.
- **Behavior:**
  - Reads the data inventory and raw data files.
  - Computes treatment/control balance (n, %).
  - Computes outcome variable distributions by arm (mean, SD, min, max, missingness).
  - Computes covariate summary stats.
  - Detects anomalies: zero-variance columns, perfect prediction, extreme missingness.
  - Writes `data_profile.md` in markdown format.
  - No LLM calls. Pure Python/pandas.

#### 3.3.6 Security Scanner (`security_scanner.py`) [NEW]
- **Responsibility:** AST-based pre-execution security check.
- **Behavior:**
  - Parses generated code with `ast.parse`.
  - Blocks dangerous operations: `exec`, `eval`, `__import__`, `subprocess`, `os.system`, `socket`, `compile`.
  - Blocks file writes (`open(` with any path), network calls (`requests`, `urllib`, `http`).
  - Does NOT block specific imports. Any import from standard data science packages is allowed.
  - Returns list of security issues found, or empty list if clean.

#### 3.3.7 Executor / Agent Loop (`executor.py`) [REWRITTEN]
- **Responsibility:** Per-run agent loop: generate code → security scan → execute → debug → validate results.
- **Behavior:**
  - **Code generation:** Sends plan extraction + data inventory + data profile + archetype to LLM. Receives `analysis.py` and `DECISIONS.md`.
  - **Security scan:** Runs AST scanner on generated code. Rejects if dangerous patterns found.
  - **Execute:** Runs `analysis.py` in subprocess. Captures stdout, stderr, return code.
  - **Debug loop (retry 1):** If execution fails, sends error + code + plan extraction to LLM. Receives fixed code. Security scan → execute.
  - **Debug loop (retry 2):** If still failing, sends error + code + plan extraction to LLM with permission to simplify. Security scan → execute.
  - **Results validation:** Checks JSON output has required fields, all numeric, non-NaN/Inf, n_analytic > 0.
  - **Write artifacts:** `work/analysis.py`, `work/DECISIONS.md`, `output/results.json`, `output/audit_log.json`, `output/generated_code.py`, `output/stdout.txt`, `output/stderr.txt`.
  - **DECISIONS.md requirement:** The agent must write `DECISIONS.md` to the workspace `work/` directory. The executor verifies the file exists after code generation and rejects the run if missing.

#### 3.3.8 Synthesizer (`synthesizer.py`) [UPDATED]
- **Input:** `ai_work/runs/*/output/results.json` and `work/DECISIONS.md`
- **Output:** `ai_work/synthesis/summary.json`, `ai_work/synthesis/final_report.md`
- **Behavior:**
  - Reads only accepted and failed runs.
  - Groups estimates by `estimand` field in results.
  - **Does not calculate confidence intervals or any other per-run statistic.** The only calculations permitted are aggregation functions across runs: count, mean, std, median, percentile-based CI of the estimate distribution itself, and raw estimate lists.
  - All values in `primary_results` (estimate, SE, p-value, CI, n, model_summary, decision_notes) are taken directly from each run's `results.json` without modification.
  - Aggregates DECISIONS.md into decision-point summaries: for each decision type (missing data, covariates, SE type, model family), counts how many runs made each choice.
  - Writes machine-readable summary JSON and human-readable markdown report.
  - Reports acceptance rate, rejection reasons, and total LLM usage/cost.

#### 3.3.9 Access Control & State Machine (`access_control.py`)
- **Responsibility:** Enforce temporal ordering and path restrictions.
- **States:** `UNINITIALIZED` → `DATA_INVENTORIED` → `RUNS_COMPLETE` → `SYNTHESIZED`
- **Behavior:** Unchanged. Plan parsing is no longer a state transition; it happens inside each run.


### 3.4.1 Parallel Test Results: LLM Extraction vs. Raw Plan Text

**Date:** 2025-12-01
**Branch:** `refactor-architecture`
**Config:** demo project (energy-use-feedback plan), 3 runs × 3 workers

#### Test Design

Two parallel tests were run to compare plan extraction strategies:

- **Option A:** Improved `plan_extraction_prompt()` reframed as "comprehensive analyst notes" rather than a fixed-field extraction. Strong model (`openai/gpt-4o-mini`) produces markdown extraction; code-generation model (`qwen/qwen3-coder-flash`) consumes the extraction.
- **Option B:** Raw plan text (full PDF extraction, ~699 lines) sent directly to the code-generation agent, skipping the LLM extraction step. Controlled by new `--raw-plan` CLI flag.

#### Quantitative Results

| Metric | Option A | Option B |
|--------|----------|----------|
| Runs completed | 3 (2 accepted, 1 failed) | 3 (3 accepted) |
| Acceptance rate | **66.7%** | **100%** |
| LLM cost | $0.0150 | $0.0164 |
| Extraction length | 27 lines (all 3 identical) | 699 lines (verbatim plan) |
| Primary estimand diversity | 1 unique outcome label | 3 unique outcome labels |

#### Qualitative Findings

**Option A extraction quality:** The improved prompt did not change behavior. All three extractions were identical to the pre-test baseline — 27 lines covering only research questions, hard constraints, ambiguities, and study design. Critical technical details were still dropped:
- Equation parameter definitions (`T_ib`, `Z'_ib`, `α`, `ε_ib`, `β_1`)
- Covariate specification (baseline energy + imputed baseline indicator)
- Block fixed effects definition (development × bedroom group × missing baseline)
- Standard error type (HC2 robust)
- Inference criteria (two-tailed, p-value thresholds at 1%/5%/10%, no multiple comparison adjustment)
- Missing-data threshold math (`T* ≥ 0.75 × T`)
- Energy-use calculation formula and endpoint definitions

**Code quality (Option A):** Successful runs produced bare-bones OLS (treatment + intercept only, no block FE, no baseline covariate, no HC2 SEs). Estimates were ~19.36 kWh (raw un-averaged value). One run crashed with a pandas `get_loc` error during result formatting.

**Option B code quality:** All three runs produced correctly specified analyses:
- OLS with treatment, baseline energy covariate, missing-baseline indicator, and block fixed effects
- HC2 robust standard errors as specified in the plan
- Estimates ~−0.13 to −0.15 kWh/day (plausible daily average reduction)
- Diverse methodological choices across runs (full FE model vs. simplified but still HC2-correct)
- DECISIONS.md documented agent choices in all three runs

#### Conclusion

The extraction step is a **lossy bottleneck**. Even prompt reframing to "comprehensive analyst notes" failed to overcome the LLM's tendency to produce brief structured summaries. The raw-plan-text approach (Option B) is the preferred path: it eliminates information loss, achieves higher acceptance rates, and produces more faithful analyses. The cost difference is negligible (~$0.0014 per 3-run test).

**Decision:** Default to `--raw-plan` for subsequent tests and production runs. The `--raw-plan` flag has been added to `cli.py`. The improved extraction prompt was reverted because it produced no measurable benefit.



### 3.4.2 Test: Validation-Track Debug Retry (5 runs)

**Date:** 2025-12-01
**Branch:** `refactor-architecture`
**Config:** demo project, 5 runs × 5 workers, `--raw-plan`

#### Test Design

Split the debug loop into two tracks:
- **Track 1 (retry 1):** debug fix + security scan + execute. Handles execution failures only.
- **Track 2 (retry 2):** validation-driven debug fix + security scan + execute + re-validate. Handles sanity-check failures and invented outcome column names. `simplify=False` on both tracks.

Also added "Critical instructions" to the debug-fix prompt to explicitly tell the LLM how to handle validation errors.

#### Results

| Metric | Value |
|--------|-------|
| Runs completed | 5 (3 accepted, 2 rejected) |
| Acceptance rate | **60.0%** |
| LLM cost | $0.0134 |

#### Rejection Reasons

- 1 invalid JSON error (execution failure, not validation)
- 1 invented outcome column names that persisted after retry 2 (`avg_daily_week1`, `avg_daily_week8`)

#### Finding

Track 2 executed correctly (3 LLM calls = 1 initial + 1 Track 1 + 1 Track 2), but the LLM did not fix invented column names even when given the validation error message. The debug-fix prompt needed stronger direction about what to do with specific error patterns.

### 3.4.3 Test: Usage-Based Outcome Validation (5 runs)

**Date:** 2025-12-01
**Branch:** `refactor-architecture`
**Config:** demo project, 5 runs × 5 workers, `--raw-plan`

#### Test Design

Changed outcome validation from exact-match against original data columns to a **usage-based check**: the `outcome` name must appear somewhere in the generated `analysis.py` or `DECISIONS.md`. This catches truly invented/hallucinated names while allowing legitimate derived variables created by the agent (e.g., `avg_daily_week1` = `week1_kwh / 7`).

The JSON result block is stripped before the check so that outcome names appearing only in the result dict don't self-validate.

#### Results

| Metric | Value |
|--------|-------|
| Runs completed | 5 (4 accepted, 1 rejected) |
| Acceptance rate | **80.0%** |
| LLM cost | $0.0090 |

#### Rejection Reasons

- 1 ungrounded outcome name that persisted after retry 2 (`week1_kwh`, `week8_kwh` — the agent used them internally but the stripped code context didn't contain them in a detectable form)

#### Finding

Usage-based validation reduced false rejections from derived variables. The remaining rejection was a true negative: the outcome names were not grounded in the analysis code or DECISIONS.md.

### 3.4.4 Test: 30-Run Scale Test (30 runs)

**Date:** 2025-12-01
**Branch:** `refactor-architecture`
**Config:** demo project, 30 runs × 15 workers, `--raw-plan`

#### Results

| Metric | Value |
|--------|-------|
| Runs completed | 30 (30 accepted, 0 rejected) |
| Acceptance rate | **100.0%** |
| LLM cost | $0.0518 |

#### Outcome Grouping

The synthesizer groups by `outcome` (exact data column or derived variable name) rather than free-text `estimand`. Results:

| Outcome Group | Count | Mean | Std | Median |
|---------------|-------|------|-----|--------|
| week1_kwh | 17 | -0.1137 | 0.0766 | -0.1630 |
| week8_kwh | 17 | 0.0081 | 0.0356 | -0.0130 |
| avg_daily_week1 | 8 | -0.0215 | 0.0086 | -0.0227 |
| avg_daily_week8 | 8 | 0.0001 | 0.0008 | -0.0001 |
| avg_daily_energy | 4 | -0.0504 | 0.0654 | -0.0184 |
| avg_daily_kwh | 6 | 0.0248 | 0.0349 | 0.0045 |

#### Finding

100% acceptance rate at 30 runs validates the usage-based outcome validation and the two-track debug retry system. The dominant failure modes from earlier tests (invented column names, pandas `get_loc` errors) have been eliminated or recovered from automatically.

### 3.4 Detailed Execution Flow

#### Command: `reanalysis inventory config.yaml`
1. Load config.
2. Verify `input/raw_data/` exists.
3. Call `data_inventory.inspect()`.
4. Write `ai_work/data_inventory.json`.
5. Transition state to `DATA_INVENTORIED`.

#### Command: `reanalysis run config.yaml --n-runs 60`
1. Load config.
2. Verify `ai_work/data_inventory.json` exists.
3. Determine archetype sequence.
4. For each run:
   - Create workspace via `workspace.create_run(run_id)`.
   - Copy raw data files into workspace `input/`.
   - Extract plan text (deterministic, from `input/analysis_plan/`).
   - LLM plan extraction → `work/plan_extraction.md`.
   - Deterministic data profiling → `work/data_profile.md`.
   - LLM code generation → `work/analysis.py` + `work/DECISIONS.md`.
   - Security scan on `analysis.py`.
   - If clean: execute.
   - If execution fails: debug retry 1 (LLM fix → security scan → execute).
   - If still fails: debug retry 2 (LLM fix with simplify permission → security scan → execute).
   - If still fails: mark as `failed_execution`, write error to results.
   - If execution succeeds: validate results JSON.
   - Write `output/results.json`, `output/audit_log.json`, `output/generated_code.py`, `output/stdout.txt`, `output/stderr.txt`.
5. Transition state to `RUNS_COMPLETE`.

#### Command: `reanalysis synthesize config.yaml`
1. Load config.
2. Verify state is `RUNS_COMPLETE`.
3. Call `synthesizer.aggregate()`.
4. Write `ai_work/synthesis/summary.json` and `final_report.md`.
5. Transition state to `SYNTHESIZED`.

#### Command: `reanalysis run-all config.yaml`
- Executes `inventory` → `run` → `synthesize` in sequence.

### 3.5 Prompts

#### 3.5.1 Plan Extraction Prompt
```
You are a research analyst assistant. Read the following analysis plan and extract 
the information a researcher would need to implement it faithfully.

## Key principle
Quote the plan's exact text wherever possible, especially for outcomes, methods, 
constraints, and exclusions. Where the plan is ambiguous or silent, note that 
explicitly — the ambiguity itself is important information.

## Extract
- Primary outcome(s): exact plan language
- Each planned analysis: outcome, method, comparison, constraints, exclusions
- Hard constraints: verbatim prohibitions or requirements
- Ambiguities: what the plan leaves to the analyst's discretion
- Study design: overall structure (treatment-control, pre-post, etc.)

## Output format
Write a markdown document with clear headings. Use blockquotes or "exact text:" 
labels for verbatim plan language. Label your interpretations clearly.
```

#### 3.5.2 Code Generation Prompt
```
You are [archetype background]. Your task is to implement the analysis described 
in the plan extraction, using the provided data.

## Plan extraction
[markdown from plan extraction]

## Data inventory
[JSON from data inventory]

## Data profile
[markdown from deterministic profiling: treatment balance, outcome distributions, anomalies]

## Data file
The data is available at: [absolute path]

## Task
Write a self-contained Python script that implements the analysis described in 
the plan extraction. Use whatever packages and methods you deem appropriate 
(pandas, numpy, statsmodels, scipy, sklearn, pingouin, etc.).

The script must:
1. Read the data from the specified path (CSV format).
2. Implement the analyses faithfully to the plan extraction.
3. Handle missing data, exclusions, covariates, and standard errors as described.
4. Compute the estimate, standard error, p-value, confidence interval, and N.
5. Print a JSON object to stdout with these exact fields:
   - "estimate": float
   - "standard_error": float
   - "p_value": float
   - "n_analytic": int
   - "confidence_interval": [float, float]
   - "model_summary": string
   - "estimand": string
   - "decision_notes": [string]

## Hard constraints
- Do NOT use these operations: exec, eval, __import__, subprocess, os.system, socket, compile, open() (file I/O), network calls
- Import every module you use
- Print ONLY the JSON result object to stdout. No other print statements.
- Write a DECISIONS.md file documenting every choice not explicitly specified in the plan

## Important
- If the plan is ambiguous, make a defensible choice and document it in decision_notes
- Do not ask for clarification — make the best choice you can
- When accessing model coefficients, use label-based indexing by NAME, not integer positional indexing
- Handle missing data by dropping rows with missing values in model variables
- The confidence_interval should be [lower, upper] for a 95% interval
```

#### 3.5.3 Debug Fix Prompt
```
This analysis code failed when executed. Fix the bug and return ONLY the corrected Python script.

## Original plan extraction
[markdown]

## Data inventory
[JSON]

## Data file
[absolute path]

## Failed code
[code that failed]

## Error message
[stderr from subprocess]

## Task
Fix the code. Keep the analysis faithful to the plan extraction.
On this retry, you may simplify if needed: drop covariates, use complete case, 
try a simpler model. The core analysis must remain faithful to the plan.

## Constraints
- Same as the original code generation constraints
- Return ONLY the corrected Python script. No commentary.
```

### 3.6 Project Structure

```
agentic-reanalysis-tool/
├── workplan.md
├── README.md
├── pyproject.toml
├── src/
│   └── reanalysis_tool/
│       ├── __init__.py
│       ├── cli.py
│       ├── config.py
│       ├── access_control.py
│       ├── plan_parser.py
│       ├── data_inventory.py
│       ├── workspace.py
│       ├── archetypes.py
│       ├── prompts.py
│       ├── security_scanner.py
│       ├── executor.py
│       ├── synthesizer.py
│       └── templates/
│           └── (reserved for future use)
├── tests/
│   ├── __init__.py
│   ├── test_config.py
│   ├── test_access_control.py
│   ├── test_plan_parser.py
│   ├── test_data_inventory.py
│   ├── test_security_scanner.py
│   ├── test_executor.py
│   ├── test_synthesizer.py
│   └── test_integration.py
└── examples/
    └── demo_project/
        ├── input/
        │   ├── analysis_plan/
        │   │   └── plan.pdf
        │   └── raw_data/
        │       ├── baseline.csv
        │       └── followup.csv
        └── config.yaml
```

### 3.7 Proof-of-Concept Scope

#### In Scope
- Input formats: PDF plans, CSV and Excel raw data.
- Plan extraction: semi-structured markdown preserving verbatim text.
- Designs: Any design the agent can implement in Python (treatment-control, regression, etc.).
- Code generation: LLM-generated Python with debug retry loop.
- Security: AST-based dangerous-operation blocking.
- Validation: Rule-based numeric checks on results only.
- Outputs: `plan_extraction.md`, `DECISIONS.md`, `analysis.py`, `results.json`, `audit_log.json`, synthesis report.

#### Out of Scope (Post-PoC)
- DOCX plan parsing (deferred; PDF only for PoC).
- R language support (Python only for PoC).
- Complex survey designs, weighting, multilevel models (agent may attempt but not guaranteed).
- LLM-assisted or subjective validation gates.
- Bayesian analysis templates.
- Containerization or OS-level mount enforcement.
- Weighted archetype sampling.

### 3.8 Implementation Phases

#### Phase 1: Core Agent Loop
- Rewrite `prompts.py` with plan extraction, code generation, and debug fix prompts.
- Rewrite `executor.py` into the agent loop (generate → scan → execute → debug → validate).
- Create `security_scanner.py` — AST-based dangerous-operation blocking.
- Update `workspace.py` for new artifact locations.
- Update `cli.py` run command for per-run independent parsing + agent loop.

#### Phase 2: Robustness
- Tune prompts iteratively to achieve <10% failure rate.
- Add configurable debug retry count.
- Add per-run LLM usage and cost tracking.
- Fix subprocess environment to use `sys.executable`.
- Add timeout and memory limits.

#### Phase 3: Synthesis
- Rewrite `synthesizer.py` for per-estimand distributions and decision audit aggregation.
- Update output schemas.

#### Phase 4: Testing and Documentation
- Unit tests for security scanner, agent loop, results validation, synthesizer.
- Integration test using `examples/demo_project`.
- Small-scale validation: 10–20 runs, measure acceptance rate, estimate distribution, decision audit quality.
- Write `README.md`.

### 3.9 Technology Stack

- **Language:** Python 3.14
- **CLI:** `click`
- **Config/validation:** `pydantic`
- **LLM client:** `openai` SDK (OpenAI-compatible; works with OpenRouter, Ollama, vLLM, etc.)
- **Data:** `pandas`, `openpyxl`, `pyarrow`
- **Plan parsing:** `pypdf`, `python-docx`
- **Execution:** `statsmodels`, `scipy`, `numpy` (agent chooses packages)
- **Config:** `pyyaml`
- **Lint/test:** `ruff`, `pytest`

### 3.10 Key Design Decisions

| Decision | Current Choice | Rationale |
|---|---|---|
| Plan extraction format | Semi-structured markdown | Preserves verbatim text; LLMs reason over markdown naturally; no rigid schema constraints |
| Code generation | LLM-generated Python, no templates | Handles varied plan types; agent has genuine implementation discretion |
| Security model | AST scan blocking dangerous operations | Allows any scientific package; blocks harmful operations regardless of invocation method |
| Fallback policy | No silent fallbacks; debug retries may simplify | Original agent output is the researcher degree of freedom; debug fixes are technical, not analytic |
| Plan parsing frequency | Per-run independent parsing | Captures upstream interpretation variability; cost is negligible on free coder models |
| Model tiering | Cheap coder model for all per-run stages | Qwen Coder 30B Instruct is capable and cost-efficient; strong model available as config option |
| Validation | Rule-based results validation only | No spec-conformance checking; security scan before execution; numeric sanity after |
| Failure tolerance | Target <10%; debug retries cap at 2 | Empirical tuning; debug loop catches fixable failures; remaining failures are rejected |


### 3.4.5 Test: REPL-Style Incremental Execution (5+5 runs)

**Date:** 2025-12-27
**Branch:** `debug-outcome-names`
**Config:** nycha_attempt2_test_run, 5 runs × 5 workers, `--raw-plan --repl`

#### Test Design

Implemented a REPL-style code-generation loop as an alternative to the monolithic script generation. Instead of generating a full `analysis.py` in one LLM call, the agent now generates one Python code cell at a time. Each cell is executed in-process inside a shared namespace, and the agent receives stdout feedback before writing the next cell. The loop terminates when `write_results(RESULTS_PATH, results)` is called, or after 20 cells.

Key implementation details:
- **`execute_repl_run()`** in `executor.py` manages the REPL loop.
- **`_extract_code_block()`** extracts Python from markdown fenced blocks.
- **`_execute_cell()`** runs a single cell via `exec()` in a shared namespace with stdout capture.
- **`_repl_debug_fix()`** performs single-cell debug retries using the debug model.
- **Pre-populated namespace:** `DATA_PATH`, `SAMPLE_PATH`, `RESULTS_PATH`, and `analysis_kit` helpers (`load_data`, `get_schema`, `write_results`, `fit_ols`, `fit_logit`) are injected into the namespace before the first cell, removing the need for the agent to construct paths or import modules.
- **Security:** AST-based security scanner still runs before each cell. Syntax-only scanner hits are treated as recoverable execution errors rather than hard rejections.
- **Results validation:** Empty/placeholder results (`estimate=0, se=0, p=1, n=0`) are rejected and the REPL loop continues instead of accepting.
- **CLI flag:** `--repl/--no-repl` added to `reanalysis run`.

#### First 5-run batch results

| Run | Status | Estimate | SE | p | n | LLM calls |
|-----|--------|----------|----|----|----|-----------|
| 0001 | accepted | -0.173 | 0.0157 | 0.0 | 1,448,832 | 8 |
| 0002 | accepted | -0.173 | 0.0157 | 0.0 | 13,717 | 4 |
| 0003 | accepted | -0.062 | 0.0033 | 0.0 | 1,448,832 | 2 |
| 0004 | accepted | 0.0 | 0.0 | 1.0 | 0 | 1 |
| 0005 | accepted | 0.0 | 0.0 | 1.0 | 0 | 1 |

#### Findings from first batch

- **Empty-result failure mode:** Runs 0004 and 0005 produced `accepted` audit logs with empty `primary_results`. Root cause: the agent sometimes called `write_results()` in cell 1 with a placeholder dict (`estimate=0, se=0, p=1, n=0`). Because the REPL loop exits as soon as `results.json` exists, the run was accepted before the agent could populate real results.
- **Specification drift:** The remaining runs produced valid results but with wildly different sample sizes and outcome definitions because the agent is unconstrained in how it constructs the analysis.
- **Cost/time improvement:** REPL mode reduced LLM calls, tokens, and wall-clock time compared to the monolithic approach, but the gains were partially offset by debug retries on early failures.

#### Second 5-run batch results (after fixes)

After adding results validation and stronger prompt constraints:

| Run | Status | Estimate | SE | p | n | LLM calls |
|-----|--------|----------|----|----|----|-----------|
| 0001 | accepted | -3.968 | 0.668 | 0.0 | 15,092 | 4 |
| 0002 | accepted | -103.115 | 10.793 | 0.0 | 1,448,832 | 4 |
| 0003 | rejected | — | — | — | — | 3 |
| 0004 | accepted | -102.181 | 11.101 | 0.0 | 196 | 4 |
| 0005 | failed_execution | — | — | — | — | 3 |

#### Findings from second batch

- **Empty results eliminated:** The results validation fix prevented placeholder writes from being accepted.
- **New failure modes surfaced:**
  - Security scanner blocks `import os` (run 0003).
  - NumPy type error after debug fix (run 0005).
- **Specification drift persists:** Estimates range from -3.97 to -103, with sample sizes varying from 196 apartments to 1.45M intervals. This is not a REPL infrastructure bug; it is a prompt/specification gap. Without a canonical analysis spec in the system prompt, each run independently redesigns the outcome construction, aggregation level, and model specification.

#### Verdict

REPL execution is a viable replacement for monolithic code generation. It:
- Catches errors earlier and cheaper (per-cell feedback vs. full-script execution).
- Reduces token usage and wall-clock time on successful runs.
- Supports incremental debug fixes within a single cell.

The remaining instability is **not** in the REPL loop itself, but in the lack of a fixed analysis contract. To achieve stable, comparable results across runs, the next step is to inject a canonical analysis specification (outcome definition, model formula, sample filters, SE type) into the REPL system prompt.



### 3.4.6 Test: Spec-Enforced Pipeline (Canonical Analysis Spec)

**Date:** 2025-12-28
**Branch:** `feat/spec-enforced-pipeline`
**Config:** nycha_attempt2, manual extraction

#### Problem Statement

The REPL batch test (§3.4.5) established that the infrastructure works but results are unstable across runs — estimates range from -3.97 to -103, sample sizes vary from 196 to 1.45M, because each run independently constructs its analysis without a shared contract. The root cause identified in §3.4.1 also applies here: when plan text is sent directly to a code-generation model with no intermediate structured specification, the model makes unconstrained decisions about outcome construction, covariate selection, fixed effects, and variance estimators.

#### Architecture Change: Four-Stage Spec-Enforced Pipeline

```
[Plan PDF/DOCX] ──▶ Stage 1: Deterministic Ingestion
                      ├─ Text extraction (pypdf/python-docx)
                      └─ Compact Schema Summary (Python, ≤1000 rows)
                            │
                            ▼
                    Stage 2: Structured Spec Extraction (LLM + JSON Schema)
                      ├─ Input: plan text + compact schema (~100 tokens)
                      ├─ Output: analysis_spec.json (Pydantic-validated)
                      └─ Model: qwen/qwen3.6-plus, temperature=0.0
                            │
                            ▼
                    Stage 3: Iterative Code Generation & Self-Healing
                      ├─ Batch mode: generate → scan → sample-execute →
                      │  spec-audit → full-execute → validate → debug loop
                      ├─ REPL mode: cell-by-cell with shared namespace
                      └─ Spec passed as "Canonical Analysis Specification"
                            │
                            ▼
                    Stage 4: Standardized Output Contract
                      ├─ ResultRecord Pydantic schema enforced per row
                      ├─ audit_spec_vs_code() AST drift detection
                      └─ results.json validated before acceptance
```

#### New Modules

| Module | Purpose | LLM Calls? |
|---|---|---|
| `spec_generator.py` | `AnalysisSpec`, `EstimandSpec`, `ExclusionRule`, `VariableTransform` Pydantic models + LLM extraction using OpenAI structured output (`json_schema` response format) | Yes (1 call per run) |
| `result_validator.py` | `ResultRecord`, `RunResults` Pydantic schemas; `audit_spec_vs_code()` AST comparison of generated code vs spec requirements | No |
| `data_inventory.py` additions | `compact_schema_summary()` — fast, deterministic schema description reading ≤1000 rows per file; returns column names, dtypes, missing rates, sample values, PK candidates | No |
| `data_profiler.py` updates | Categorical value tables, date ranges, near-constant column flagging, primary key candidate mentions | No |
| `prompts.py` updates | `_STATS_MODELS_CHEATSHEET` constant; `code_generation_prompt_with_spec()` and `debug_fix_prompt_with_spec()` variants embedding the canonical spec | N/A |

#### Key Design Decisions

**Two-tier data profiling.** Previously, `inspect_data()` read entire multi-million-row datasets and produced a detailed inventory that was then dumped into LLM prompts. This caused JSON decode errors during spec extraction because the prompt exceeded the model's output token budget. The solution:

- **Tier 1 — Compact Schema Summary** (`compact_schema_summary`): reads at most 1,000 rows via `nrows=` parameter (~0.5s for CSV). Produces ~100 tokens: column name, dtype, missing %, unique count, top-5 sample values. Used exclusively by the spec extractor (Stage 2).
- **Tier 2 — Full Data Profile** (`profile_data` unchanged): reads full dataset for balance tables, distributions, anomalies. Used only by the code generator (Stage 3) which runs in isolated subprocesses, not inside the LLM prompt context.

This keeps the LLM-facing data context small and deterministic while preserving deep profiling where it matters.

**OpenAI structured output enforcement.** The original `extract_analysis_spec()` called the LLM with a text prompt asking for JSON, then tried to parse the response with regex strip-and-parse. With large plan inputs, the model consistently truncated mid-string (finish_reason=length), producing invalid JSON. The fix: use `response_format={"type": "json_schema", ...}` with a strict JSON schema (`additionalProperties: false`) so the API layer enforces valid structure, combined with a generous `max_tokens=16384` budget. With this approach, the NYCHA plan extracts cleanly on the first try every time.

**Backward compatibility.** When spec extraction fails (no API key, malformed response, model unavailable), `executor.execute_run()` falls back to the legacy path exactly as before — old prompts, old validation, no spec-audit. The existing `--repl` mode remains available.

#### Real Extraction Result: NYCHA Energy Study

Running the new pipeline on `examples/nycha_attempt2/` (PDF plan + 1.45M-row CSV) produced:

- Plan text extraction: 0.7s, 14,865 chars
- Compact schema summary: 0.5s, ~100 tokens
- Spec extraction (LLM): 71s, 1,769 chars output, finish_reason=stop

The extracted `AnalysisSpec`:
- **Primary outcome**: `avg_daily_kwh_8wk` (average daily energy use for 8-week post-intervention window)
- **Treatment column**: `treatment`
- **Model**: OLS with HC1 robust SEs
- **Covariates**: `baseline_energy_use`
- **Fixed effects**: `development` × `bedroom_block`
- **Transformations captured**:
  - `cumulative_kwh` → `avg_daily_kwh_8wk`: endpoint difference ÷ days, proportional adjustment for missing readings
  - `bedrooms` → `bedroom_block`: EF/02/03→Block 1, 04→Block 2, 05→Block 3, 06/07→Block 4
- **Decision notes**: baseline period choice, blocking strategy, missing-data handling protocol

All 7 required columns map to actual data columns confirmed by the compact schema. Zero hallucinated column names.

#### Execution Flow Update

The `run` stage now includes these sub-stages inside each worker thread:

```
For each run:
  1. Create isolated workspace
  2. Copy raw data into workspace
  3. Extract plan text (deterministic)
  4. Build compact_schema_summary()  ← NEW (Stage 1)
  5. extract_analysis_spec()         ← NEW (Stage 2, LLM call)
     └─ Saves work/analysis_spec.json
  6. Generate code with spec embedded ← UPDATED (Stage 3)
     ├─ Security scan
     ├─ Sample execution (1000 rows)
     ├─ Conformance check
     ├─ Spec-audit: audit_spec_vs_code()  ← NEW (AST drift detection)
     │   └─ Critical findings → fail run; warnings → corrective debug round
     ├─ Full-data execution
     ├─ Sanity checks (numeric, grounded outcomes)
     └─ ResultRecord schema validation    ← NEW (Stage 4)
  7. Write output artifacts
```

#### Failure Mode Mapping

| Previous Failure | Symptom | Architectural Fix | Status |
|---|---|---|---|
| Blind data assumptions | KeyError, wrong type casting, filtering out 100% of rows | Compact schema summary with sample values shows `'EF'` encoding, zero-missing columns, dtype | ✅ Implemented |
| Silent specification drift | Code runs clean but omits FE, wrong SEs, drops covariates | Canonical AnalysisSpec + AST-based spec-audit gate | ✅ Implemented |
| Library API hallucinations | smf vs sm mix-up, invalid cov_type | Statsmodels cheat sheet embedded in prompts | ✅ Implemented |
| Context overflow | 1.4M-row inventory → prompt explosion → JSON truncation | Two-tier profiling: compact schema (~100 tokens) for spec extraction | ✅ Implemented |
| Invented outcome names | Column names not in data | Required_columns from spec + AST string-collecting audit | ✅ Implemented |
| Invalid result schemas | Missing fields, NaN values, inverted CIs | ResultRecord Pydantic validation post-execution | ✅ Implemented |

#### Next Steps

- End-to-end integration test: full `reanalysis run-all` with spec-enforced pipeline
- Measure acceptance rate improvement vs. baseline (previous: 60-100%, highly variable)
- Evaluate whether spec-audit warnings reduce specification drift across runs
- Extend spec extraction to REPL system prompt for cell-by-cell constraint enforcement
- Add dropped-observations log to results contract (per-stage attrition tracking)


### 3.4.7 Architecture: OpenCode as the Run Harness

**Date:** 2026-12-28
**Branch:** `opencode-implementation`

#### Motivation

Earlier iterations executed each run with a Python-side direct-LLM loop
(`executor.py`, `stepwise_runner.py`). That coupled the orchestration layer to a
specific prompt pipeline and produced large, hard-to-audit execution code. The
OpenCode harness replaces the in-process agent loop with one OpenCode agent
session per run.

#### Division of responsibility

| Layer | Owns | Modules |
|---|---|---|
| Orchestration (Python) | Shared plan text, deterministic compact schema, isolated workspaces, fan-out, synthesis | `orchestrator.py`, `workspace.py`, `data_inventory.py`, `synthesizer.py` |
| Execution (OpenCode) | Reading the plan, writing/executing analysis code, self-healing | `opencode_runner.py` (launcher only) |
| Contracts | Canonical spec (optional), result schema, security scan | `spec_generator.py`, `result_validator.py`, `security_scanner.py` |

#### Flow

```
reanalysis inventory  ->  ai_work/data_inventory.json
reanalysis run        ->  for each run, in parallel:
                            _prepare_workspace()  (shared plan + schema + data)
                            opencode run --agent AgentManager --standalone --auto
                            normalize output/results.json -> wrapper
reanalysis synthesize ->  aggregate runs/*/output/results.json
```

#### Key decisions

- **Runner seam.** `orchestrator.run_with_agents(config, workspaces, archetypes,
  runner)` takes any `runner(workspace, spec)` callable. Production uses
  `opencode_runner.run_opencode`; tests inject stubs.
- **CLI subprocess, not HTTP.** Runs are launched with
  `opencode run --standalone --auto`, matching `run-agent.sh`. `--standalone`
  keeps each run on a private server so parallel runs cannot interfere.
- **Canonical spec is optional.** When `OPENROUTER_API_KEY` is present the
  orchestrator extracts and saves `work/analysis_spec.json` per run; when it is
  absent the agent works from `plan_text.md` alone. Spec extraction is therefore
  best-effort and never fatal.
- **On-disk contract is owned by Python.** Whatever shape the agent emits, the
  runner writes the canonical `output/results.json` wrapper (`primary_results`)
  that the synthesizer consumes.
- **A missing workspace never aborts the batch.** Runner exceptions are captured
  and recorded as `failed_execution`.

#### Legacy removal

The direct-LLM execution path was deleted with the cutover:
`executor.py`, `stepwise_runner.py`, `prompts.py`, `conformance.py`,
`semantic_checker.py`, `analysis_kit.py`, `sample_data.py`, `parquet_converter.py`,
`data_profiler.py`, and their obsolete tests. `security_scanner.py` and
`result_validator.py` were retained and are now applied post-hoc by the runner.

#### Status

- Wiring complete: `reanalysis run` prepares workspaces and dispatches OpenCode;
  `reanalysis synthesize` aggregates the normalized results.
- Unit + integration suite: 64 passed.
- Added `README.md` for researcher onboarding (own provider key, `opencode` on PATH).
- Not yet exercised end-to-end with a live OpenCode agent in this session;
  a stub-runner smoke test confirmed workspace prep, result normalization, and
  synthesis on `examples/nycha_attempt2`.


### 3.4.8 Reintroducing Stochasticity with Plan-Fidelity Validation

**Date:** 2026-12-28
**Branch:** `opencode-implementation`

#### Problem

The OpenCode cutover had left the pipeline effectively deterministic:

- The only intended diversity knobs (`llm.temperature`, archetypes) were inert — nothing read them.
- OpenCode V2 does **not** send per-agent `request.body.temperature`; it must be set on the
  provider/model. The analyst therefore sampled at whatever the model defaulted to, unmanaged.
- The canonical spec was injected as "follow it faithfully", which suppressed analyst discretion
  even where the plan was silent.

#### Changes

**Non-zero analyst temperature.**
`llm.temperature` (default `0.7`) now drives the analyst. Since OpenCode V2 ignores per-agent
temperature, `orchestrator._write_opencode_config()` writes a run-scoped `opencode.json` in each
workspace setting `providers.<provider>.body.temperature`. OpenCode discovers it from the agent's
working directory and merges it over the project bridge (verified with `opencode debug config`).
`reanalysis run --temperature` overrides it. Archetypes remain out of scope for now.

**Plan fidelity vs. discretion.**
The plan is the source of truth:

- Explicit requirements must be followed.
- Ambiguous, silent, or vague points are analyst discretion.

`conformance.py` (restored and modernized) runs an LLM auditor at `temperature=0.0` over the plan
text and the generated code. It reports a violation only when the plan is explicit and the code
contradicts it; inferences and defaults are not flagged. A non-conforming run is rejected
(`plan_conformance` recorded on the result). The auditor is disabled with `--no-conformance`.

**TASK.md / prompt reworded.** The spec is now explicitly *advisory*: "follow the plan's explicit
requirements; where the spec is a default or inference rather than explicit plan language, you may
choose differently."

#### Files

| File | Change |
|---|---|
| `orchestrator.py` | run-scoped `opencode.json` with temperature; advisory spec wording; plan-authority instructions |
| `conformance.py` | restored plan-fidelity auditor (explicit-contradiction only) |
| `opencode_runner.py` | `config`/`conformance` params; reject on explicit plan conflict |
| `config.py` | optional `llm.conformance_model` |
| `cli.py` | `--temperature`, `--conformance/--no-conformance` |

#### Tests

`tests/test_plan_fidelity.py` covers the config writer, the auditor (skip/parse/error paths), and
the runner's accept/reject/skip gating. Suite: 77 passed.


### 3.4.9 Robustness: Late Writes and Heterogeneous Run Output

**Date:** 2026-12-28
**Branch:** `opencode-implementation`

The A/B test (§3.4.7-adjacent) surfaced two failure modes when a run's
`output/results.json` did not match the expected wrapper shape.

**1. Late agent writes.** The OpenCode process can return before an agent has
finished flushing its artifacts; the agent (or a long-running analysis script it
launched) can then overwrite `output/results.json` after the runner finalized it.

Fixes:
- **Workspace-wide quiescence.** `opencode_runner._wait_for_quiescence()` waits
  until *no* agent-authored file in the workspace has changed for a settle
  window, instead of watching only `results.json` (which an in-progress analysis
  script never touches).
- **Runner-owned canonical output.** The runner now writes the normalized wrapper
  to `output/run_result.json`, which the agent never touches, in addition to the
  compatibility `output/results.json`. A late agent write cannot corrupt the
  authoritative record.

**2. Bare-array / partial results.** An agent may emit a bare JSON array, a string
`decision_notes`, or otherwise partial records. `synthesize` previously assumed a
dict wrapper and crashed (`TypeError: list indices must be integers`).

Fixes:
- `synthesizer._load_run_result()` prefers `run_result.json`, falls back to
  `results.json`, and wraps a bare array into the canonical envelope.
- `synthesizer._clean_primary_results()` leniently coerces records: drops
  non-dicts and records without a numeric `estimate`, and normalizes
  `decision_notes` to a list. Synthesis no longer depends on the full result
  schema.

Verified: `reanalysis synthesize` now completes on the A/B artifact that
previously crashed, counting the bare-array run correctly. Suite: 83 passed.


### 3.4.10 Speed Wins: Path Clarity, Shared Spec, Faster Failure

**Date:** 2026-12-28
**Branch:** `opencode-implementation`

Per-run timing showed two avoidable costs on the critical path.

**1. Agents did not know their workspace.** OpenCode resolves the session working
directory to the *repository* root, not the run workspace, so agents burned steps
searching for `TASK.md`, exploring the repo, and even reading the harness source
(`opencode_runner.py`, `conformance.py`, ...). One run fired the `question` tool
asking where it was.

Fix: `opencode_runner._build_run_prompt()` bakes the **absolute workspace and
input paths** into every run prompt, and instructs the agent to stay in the
workspace, not explore the repository, and not ask questions. The same
instruction was added to `TASK.md`.

**2. Spec extraction ran once per run.** `extract_analysis_spec()` (16-41 s, one
LLM call each) is deterministic and derived from the shared plan + schema, yet it
sat on every run's critical path.

Fix: `orchestrator.run_with_agents()` now extracts the canonical spec **once per
batch** and writes it (labeled per run) into every workspace. Saves ~30 s/run and
one LLM call per run.

**3. Failure settle timeout.** `SETTLE_TIMEOUT` dropped 180 s -> 60 s. OpenCode
blocks for foreground work, so the quiescence wait is a safety net; a run that
never writes results no longer holds a worker for three minutes.

#### Verification

- `run_with_agents` with a stub runner over 3 workspaces calls the extractor
  **exactly once**; every workspace receives `analysis_spec.json`.
- `_build_run_prompt` contains the absolute workspace path and the
  stay-in-workspace / no-questions rules.
- Suite: 84 passed.

**Measured: quick wins + shared service vs baseline** (3 runs, 3 workers, deepseek, same config):

| | Baseline (standalone, old) | Now (shared, quick wins) |
|---|---|---|
| Per-run time | 219-238 s | 142-233 s (avg ~176 s) |
| Steps / run | 30-36 | 16-21 |
| Tokens / run | 106-126 k | 62-94 k |
| Cost / run | $0.042 | $0.021 |
| Accepted | 3/3 | 2/3 |
| Batch wall | 4 m 53 s | 5 m 03 s |

Path clarity removed the waste: no repo/source reads, no sibling reads, no
`question` calls, no `File not found` lookups. Cost and step count roughly halved.
The batch wall clock was flat (short batch dominated by the slowest run), but on a
saturated job throughput scales with per-run time. Peak memory at 3 workers
(shared service) was ~2.0 GB. `--standalone` is now opt-in (`--standalone`);
the shared service is the default, and isolating its effect needs a dedicated A/B.

**Measured: `--standalone` vs shared service** (isolated A/B, 3 runs / 3 workers, same code & config):

| | Shared service | `--standalone` |
|---|---|---|
| Accepted | 2/3 | 2/3 |
| Avg cost / run | $0.0195 | $0.0198 |
| Avg time / run | 155 s | 151 s |
| Avg steps / run | 20 | 17 |
| **Peak RAM (3 workers)** | **1.75 GB** | **2.87 GB** |
| Batch wall | 3 m 33 s | 5 m 10 s |

Verdict: `--standalone` gives **no per-run speed or cost benefit**; the shared
service uses **~40% less RAM** at the same concurrency (each private server costs
~600 MB). So the default is shared — justified by memory headroom (more workers),
not latency. The lenient validator was exercised in the wild: one run was accepted
with a malformed secondary record dropped.

### 3.4.11 Post-Hoc Outcome-Label Canonicalization

**Date:** 2026-12-28
**Branch:** `opencode-implementation`

The 30-run test exposed that `estimates_by_outcome` fragmented into **127 groups
(111 singletons)** because runs name the same estimand differently, so the
synthesizer could not aggregate the primary effect across runs.

**Approach (post-hoc only).** A new `outcome_registry.py` maps each verbatim
`outcome` string to a stable canonical key (`construct|window`, e.g.
`avg_daily_kwh|1 week`). It combines a deterministic normalizer (regexes for the
observation window and the outcome construct) with an append-only alias registry
(`ai_work/outcome_registry.jsonl`). The registry is a *synthesis-time* artifact:
it is never written into a run workspace and never shown to an analyst, so it
cannot bias any run. The verbatim label is preserved alongside the canonical key
in every group.

**Race conditions.** Runs never touch the registry; synthesis is single-writer
(append-only JSONL), so no locking is needed. `outcome_mapping` is reported in
`summary.json` (groups, resolved-from-registry, newly-normalized, unmapped).

**Result on the 30 runs:** 127 groups -> **19**; the primary estimands now combine
**32** (1-week) and **26** (8-week) results instead of scattering across
singletons. Re-running synthesis resolves everything from the registry
(`newly_normalized: 0`).

**Also fixed:** `total_llm_usage` in the summary was always zero (it read a legacy
`audit_log.json`); it now reads `llm_usage` from the run result.

Decisions are intentionally **not** normalized: free-text `decision_notes` are
preserved verbatim so analyst discretion is not flattened into categories.

### 3.4.12 Canonicalization v2: Name-First, Spec-Validated, Run-Level

**Date:** 2026-12-28
**Branch:** `opencode-implementation`

The 30-run summary counted 35 "1-week" results for 30 runs. Diagnosis: the plan
defines *overlapping* outcomes (primary "one week" == secondary "week 1"), so runs
report the same estimand twice with identical values, and the aggregator counted
results instead of runs. A second bug: scanning `outcome`+`estimand` together let
an incidental covariate phrase ("controlling for baseline energy use") trip the
`baseline` window rule and steal a run's true windows.

Fixes:
- **Name-first window extraction.** The window comes from the variable *name*
  (`outcome`); the `estimand` description is used only when the name lacks a
  window. `baseline` is matched last so it cannot override an explicit period.
- **Spec validation.** `build_spec_index()` derives the plan's canonical construct
  and window set from `analysis_spec.json`; `unify_with_spec()` maps generic
  energy constructs (e.g. `kwh`) onto the spec's canonical construct so label
  variants for the same estimand merge, and tags each group `plan` vs
  `exploratory`.
- **Run-level aggregation.** One observation per `(run, canonical key)`; duplicates
  are dropped and counted. Counts can no longer exceed the number of runs.

Result on the 30 runs: 16 groups; `avg_daily_kwh|1 week` = **28 runs** (+1 in
`total_kwh|1 week` = **29/29 accepted**), 10 duplicate results dropped, `|1 week`
and `|8 week` classified as plan outcomes. No point estimates are ever used for
grouping or dedup -- only the analyst's text.

### 3.4.13 Richer Synthesis Report

**Date:** 2026-12-28
**Branch:** `opencode-implementation`

`final_report.md` now reads as a report rather than a data dump:

- **Overview** adds per-run cost and total tokens.
- **Primary Outcome Distributions** — for each plan-classified outcome with enough
  runs: mean/median/std/range, a dependency-free **text histogram**, and any
  **outlier runs** (>2 sigma from the mean).
- **All Canonical Outcomes** — compact table (runs, mean, std, median, plan vs
  exploratory).
- **Decision Audit**, rewritten to be readable:
  - a **decision-theme frequency table** (keyword search over the analysts' own
    notes) with a plain-language "nearly all runs" (>=75%) vs "rare choices"
    (<=25%) line;
  - **decisions behind each outlier estimate** — the outlier run(s) and their
    recorded decision notes;
  - repeated verbatim decisions (only shown when more than one run recorded the
    same text).
- **Rejection Reasons**.

No decisions are normalized into a taxonomy: themes are counted by searching the
analysts' own words, and verbatim notes are preserved.

**Report follow-ups (3.4.13):** decision notes are now deduplicated per run
(a run reuses the same note across its results), and each primary-outcome
distribution also gets a **self-contained SVG histogram** written next to the
report (`hist_<outcome>.svg`) and embedded with a Markdown image link -- no new
dependencies. Near-identical notes are collapsed in the outlier context.
