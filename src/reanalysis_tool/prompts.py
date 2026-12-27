"""Prompt fragments for plan extraction, code generation, and debug fixes."""
from __future__ import annotations

import json

from reanalysis_tool.archetypes import ARCHETYPES

_STATS_MODELS_CHEATSHEET = """## Statsmodels / formula syntax reference
- OLS with robust (heteroskedasticity-consistent) standard errors:
  `smf.ols(formula, data).fit(cov_type='HC2')`
- Logistic regression with robust standard errors:
  `smf.logit(formula, data).fit(cov_type='HC2')`
- Common `cov_type` values: 'nonrobust', 'HC0', 'HC1', 'HC2', 'HC3'
- Accessing results on a fitted result object:
  - `.params` -> coefficients (use label-based indexing by NAME, e.g. `res.params['x1']`)
  - `.bse` -> standard errors
  - `.pvalues` -> p-values
  - `.conf_int()` -> confidence intervals (a DataFrame)
  - `.summary()` -> human-readable summary string
- Formula syntax: `'y ~ x1 + x2 + C(treatment)'`
  - Use `C(col)` to treat a column as categorical
  - Use `:` for interactions (e.g. `'y ~ x1 + x2 + x1:x2'`)
  - Use `*` for main effects plus their interaction
- Never mix the `smf` API (formula-based) with the `sm` API (array-based); pick one and use it consistently.
"""


def plan_extraction_prompt(plan_text: str) -> str:
    return """You are a research analyst assistant. Read the following analysis plan and extract 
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
"""


def code_generation_prompt(
    plan_extraction: str,
    data_inventory: dict,
    data_profile: str,
    data_path: str,
    archetype_id: str,
) -> str:
    archetype = ARCHETYPES[archetype_id]
    return f"""You are a research analyst with the following background:

## Analyst Background
{archetype.background}

## Plan extraction
{plan_extraction}

## Data inventory
{data_inventory}

## Data profile
{data_profile}

## Data file
The data is available at: {data_path}

## Task
Write a self-contained Python script that implements the analysis described in 
the plan extraction. Use whatever packages and methods you deem appropriate 
(pandas, numpy, statsmodels, scipy, sklearn, pingouin, etc.).

The script must:
1. Read the data from the specified path (CSV or Excel format).
2. Implement the analyses faithfully to the plan extraction.
3. Handle missing data, exclusions, covariates, and standard errors as described.
4. Compute the estimate, standard error, p-value, confidence interval, and N.
5. Print a JSON array of result objects to stdout — one object per planned analysis or estimand. Each object must have these exact fields:
   - "outcome": string (exact column name from the data file used as the dependent variable)
   - "estimate": float
   - "standard_error": float
   - "p_value": float
   - "n_analytic": int
   - "confidence_interval": [float, float]
   - "model_summary": string
   - "estimand": string
   - "decision_notes": [string]
   - "standardized_effect": optional object, e.g. {{"type": "cohens_d", "value": float, "definition": "raw_mean_difference / pooled_sd", "note": "optional"}}

## Hard constraints
- Do NOT use these operations: exec, eval, __import__, subprocess, os.system, socket, compile, open() (file I/O), network calls
- Import every module you use
- Print ONLY the JSON result array to stdout. No other print statements.
- When accessing model coefficients, use label-based indexing by NAME, not integer positional indexing
- Handle missing data by dropping rows with missing values in model variables
- The confidence_interval should be [lower, upper] for a 95% interval

## Important
- If the plan is ambiguous, make a defensible choice and document it in decision_notes
- Do not ask for clarification — make the best choice you can

## Execution note
The code will be executed directly via subprocess. Do not rely on interactive input or REPL features.
"""


def debug_fix_prompt(
    plan_extraction: str,
    data_inventory: dict,
    data_profile: str,
    data_path: str,
    failed_code: str,
    error_message: str,
    archetype_id: str,
    simplify: bool = False,
) -> str:
    archetype = ARCHETYPES[archetype_id]
    simplify_instruction = ""
    if simplify:
        simplify_instruction = """On this retry, you may simplify if needed: drop covariates, use complete case, 
try a simpler model. The core analysis must remain faithful to the plan extraction.\n"""

    return f"""You are a research analyst with the following background:

## Analyst Background
{archetype.background}

## Plan extraction
{plan_extraction}

## Data inventory
{data_inventory}

## Data profile
{data_profile}

## Data file
The data is available at: {data_path}

## Failed code
```python
{failed_code}
```

## Error message
```
{error_message}
```

## Task
Fix the code. Keep the analysis faithful to the plan extraction.
{simplify_instruction}
## Critical instructions
- If the error message contains "Invalid outcome column(s)", rename the invented column names to exactly match the valid columns listed in the error message. Do not invent alternative names.
- If the error message contains "Post-execution sanity check failed", fix the specific missing or invalid field mentioned.
- Do NOT change the analysis design, drop covariates, or simplify the model unless the simplify flag is set.
## Constraints
- Do NOT use these operations: exec, eval, __import__, subprocess, os.system, socket, compile, open() (file I/O), network calls
- Import every module you use
- Print ONLY the JSON result array to stdout. No other print statements.
- Return ONLY the corrected Python script. No commentary, no markdown fences.
"""


def code_generation_prompt_with_spec(
    plan_extraction: str,
    data_inventory: dict,
    data_profile: str,
    data_path: str,
    archetype_id: str,
    analysis_spec: dict | None = None,
) -> str:
    archetype = ARCHETYPES[archetype_id]
    spec = analysis_spec if analysis_spec is not None else {}
    spec_json = json.dumps(spec, indent=2, default=str)
    return f"""You are a research analyst with the following background:

## Analyst Background
{archetype.background}

## Plan extraction
{plan_extraction}

## Data inventory
{data_inventory}

## Data profile
{data_profile}

## Data file
The data is available at: {data_path}

## Canonical Analysis Specification
```json
{spec_json}
```
You MUST follow this Canonical Analysis Specification exactly. It is the
authoritative, machine-generated description of the analyses to run: use the
specified outcomes, methods, comparisons, covariates, constraints, and
exclusions verbatim. Do not substitute your own choices for anything the
specification states. If the specification conflicts with your reading of the
plan, the specification wins.

{_STATS_MODELS_CHEATSHEET}

## Task
Write a self-contained Python script that implements the analysis described in
the plan extraction and the Canonical Analysis Specification. Prefer the exact
method and estimator named in the specification; use whatever packages those
methods require (pandas, numpy, statsmodels, scipy, sklearn, pingouin, etc.).

The script must:
1. Read the data from the specified path (CSV or Excel format).
2. Implement the analyses faithfully to the plan extraction and the Canonical
   Analysis Specification, following the specification exactly.
3. Handle missing data, exclusions, covariates, and standard errors as described.
4. Compute the estimate, standard error, p-value, confidence interval, and N.
5. Print a JSON array of result objects to stdout — one object per planned analysis or estimand. Each object must have these exact fields:
   - "outcome": string (exact column name from the data file used as the dependent variable)
   - "estimate": float
   - "standard_error": float
   - "p_value": float
   - "n_analytic": int
   - "confidence_interval": [float, float]
   - "model_summary": string
   - "estimand": string
   - "decision_notes": [string]
   - "standardized_effect": optional object, e.g. {{"type": "cohens_d", "value": float, "definition": "raw_mean_difference / pooled_sd", "note": "optional"}}

## Hard constraints
- Do NOT use these operations: exec, eval, __import__, subprocess, os.system, socket, compile, open() (file I/O), network calls
- Import every module you use
- Print ONLY the JSON result array to stdout. No other print statements.
- When accessing model coefficients, use label-based indexing by NAME, not integer positional indexing
- Handle missing data by dropping rows with missing values in model variables
- The confidence_interval should be [lower, upper] for a 95% interval

## Important
- If the Canonical Analysis Specification is silent or ambiguous, make a defensible choice and document it in decision_notes
- Do not ask for clarification — make the best choice you can

## Execution note
The code will be executed directly via subprocess. Do not rely on interactive input or REPL features.
"""


def debug_fix_prompt_with_spec(
    plan_extraction: str,
    data_inventory: dict,
    data_profile: str,
    data_path: str,
    failed_code: str,
    error_message: str,
    archetype_id: str,
    simplify: bool = False,
    analysis_spec: dict | None = None,
) -> str:
    archetype = ARCHETYPES[archetype_id]
    spec = analysis_spec if analysis_spec is not None else {}
    spec_json = json.dumps(spec, indent=2, default=str)
    simplify_instruction = ""
    if simplify:
        simplify_instruction = """On this retry, you may simplify if needed: drop covariates, use complete case, 
try a simpler model. The core analysis must remain faithful to the plan extraction
and the Canonical Analysis Specification.\n"""

    return f"""You are a research analyst with the following background:

## Analyst Background
{archetype.background}

## Plan extraction
{plan_extraction}

## Data inventory
{data_inventory}

## Data profile
{data_profile}

## Data file
The data is available at: {data_path}

## Canonical Analysis Specification
```json
{spec_json}
```
You MUST follow this Canonical Analysis Specification exactly. It is the
authoritative description of the analyses to run; use its specified outcomes,
methods, comparisons, covariates, constraints, and exclusions verbatim. The
specification wins over any conflicting reading of the plan.

{_STATS_MODELS_CHEATSHEET}

## Failed code
```python
{failed_code}
```

## Error message
```
{error_message}
```

## Task
Fix the code. Keep the analysis faithful to the plan extraction and to the
Canonical Analysis Specification, following the specification exactly.
{simplify_instruction}
## Critical instructions
- If the error message contains "Invalid outcome column(s)", rename the invented column names to exactly match the valid columns listed in the error message. Do not invent alternative names.
- If the error message contains "Post-execution sanity check failed", fix the specific missing or invalid field mentioned.
- Do NOT change the analysis design, drop covariates, or simplify the model unless the simplify flag is set.
- Do NOT deviate from the Canonical Analysis Specification; fix the code so it conforms to it.
## Constraints
- Do NOT use these operations: exec, eval, __import__, subprocess, os.system, socket, compile, open() (file I/O), network calls
- Import every module you use
- Print ONLY the JSON result array to stdout. No other print statements.
- Return ONLY the corrected Python script. No commentary, no markdown fences.
"""
