"""Prompt fragments for plan extraction, code generation, and debug fixes."""
from __future__ import annotations

from reanalysis_tool.archetypes import ARCHETYPES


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
