"""Prompt fragments for spec generation."""
from __future__ import annotations

from reanalysis_tool.archetypes import ARCHETYPES


def spec_generation_prompt(plan_text: str, data_inventory: dict, archetype_id: str) -> str:
    archetype = ARCHETYPES[archetype_id]
    return f"""You are a research analyst with the following background:

## Analyst Background
{archetype.background}

## Analysis Plan
{plan_text}

## Data Inventory
{data_inventory}

## Task
Produce an analysis specification JSON with exactly these keys:
{{
  "run_id": "string",
  "archetype": "{archetype_id}",
  "plan_contract_path": "input/plan_contract.json",
  "plan_evidence_path": "input/plan_evidence.yaml",
  "data_inventory_path": "input/data_inventory.json",
  "files_to_use": ["string"],
  "planned_analyses": [
    {{
      "id": "string",
      "name": "string",
      "section": "string",
      "source_text": "string",
      "is_primary": true,
      "outcome": {{
        "plan_label": "string",
        "exact_text": "string",
        "mapped_variable": "string",
        "file": "string",
        "rationale": "string"
      }},
      "treatment_variable": {{
        "mapped_variable": "string",
        "file": "string"
      }},
      "estimand": "string",
      "exclusion_criteria": ["string"],
      "statistical_method": {{
        "model_family": "string",
        "covariates": ["string"],
        "standard_errors": "string",
        "transformations": ["string"],
        "exact_text": "string"
      }},
      "hypothesis_test": "string",
      "other_notes": ["string"],
      "assumptions": ["string"]
    }}
  ],
  "decision_audit": [
    {{
      "decision_point": "string",
      "plan_constraint": "string",
      "archetype_guidance": "string",
      "options_considered": ["string"],
      "choice": "string",
      "rationale": "string",
      "data_evidence": "string"
    }}
  ]
}}

Rules:
- Use ONLY the analysis plan and data inventory provided above.
- Do not reference files outside the workspace input directory.
- Map variables to files and sheets explicitly.
- The planned_analyses array must include EVERY test or reported result specified in the plan. Include primary analyses, sensitivity analyses, exploratory analyses, and subgroup analyses.
- For each planned analysis, include ALL exclusion criteria that apply to that specific analysis.
- Use exact plan language in source_text and exact_text fields.
- The decision_audit array must document EVERY researcher degree of freedom you faced when constructing the analysis spec.
- If any mapping is ambiguous, leave it to the evaluator and note it in assumptions or other_notes.
- Return ONLY valid JSON. No markdown fences, no commentary.
"""


def sanitize_spec(spec: dict, available_columns: list[str]) -> dict:
    """Sanitize spec fields to remove LaTeX/math notation and replace with plain language."""
    import re
    
    def sanitize_text(text: str) -> str:
        if not isinstance(text, str):
            return text
        # Remove LaTeX math notation: $...$, \(...\), \[...\]
        text = re.sub(r'\$[^$]*\$', '', text)
        text = re.sub(r'\\([^)]*\\)', '', text)
        text = re.sub(r'\[[^\[\]]*\]', '', text)
        # Remove common math symbols
        text = re.sub(r'[αβγδεζηθικλμνξοπρστυφχψωΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ]', '', text)
        text = re.sub(r'[_^]', '', text)
        # Clean up extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        return text
    
    def sanitize_list(items: list) -> list:
        if not isinstance(items, list):
            return items
        return [sanitize_text(item) if isinstance(item, str) else item for item in items]
    
    def sanitize_covariates(covariates: list) -> list:
        if not isinstance(covariates, list):
            return covariates
        result = []
        for cov in covariates:
            if isinstance(cov, str):
                # Check if it's a real column name
                if cov in available_columns:
                    result.append(cov)
                else:
                    # Sanitize math notation
                    clean = sanitize_text(cov)
                    if clean and clean in available_columns:
                        result.append(clean)
                    # Don't add hallucinated names
            else:
                result.append(cov)
        return result
    
    sanitized = spec.copy()
    if 'planned_analyses' in sanitized:
        for analysis in sanitized['planned_analyses']:
            # outcome is a dict, sanitize its string fields
            if 'outcome' in analysis and isinstance(analysis['outcome'], dict):
                for key, val in analysis['outcome'].items():
                    if isinstance(val, str):
                        analysis['outcome'][key] = sanitize_text(val)
            elif 'outcome' in analysis and isinstance(analysis['outcome'], str):
                analysis['outcome'] = sanitize_text(analysis['outcome'])
            if 'estimand' in analysis and isinstance(analysis['estimand'], str):
                analysis['estimand'] = sanitize_text(analysis['estimand'])
            if 'exclusion_criteria' in analysis:
                analysis['exclusion_criteria'] = sanitize_list(analysis.get('exclusion_criteria', []))
            if 'statistical_method' in analysis:
                method = analysis['statistical_method']
                if isinstance(method, dict):
                    if 'covariates' in method:
                        method['covariates'] = sanitize_covariates(method.get('covariates', []))
                    if 'exact_text' in method and isinstance(method['exact_text'], str):
                        method['exact_text'] = sanitize_text(method['exact_text'])
            if 'other_notes' in analysis:
                analysis['other_notes'] = sanitize_list(analysis.get('other_notes', []))
            if 'assumptions' in analysis:
                analysis['assumptions'] = sanitize_list(analysis.get('assumptions', []))
    return sanitized



def generate_analysis_code_prompt(spec: dict, data_inventory: dict, data_path: str, archetype_id: str) -> str:
    archetype = ARCHETYPES[archetype_id]

    # Extract column names from data inventory for the prompt
    column_names = []
    for file_info in data_inventory.get("files", []):
        for col in file_info.get("columns", []):
            column_names.append(col.get("name", ""))
    column_list = ", ".join(column_names) if column_names else "see data file header"

    # If spec contains only one analysis, use that; otherwise use the full spec
    analyses = spec.get("planned_analyses", [])
    if len(analyses) == 1:
        analysis = analyses[0]
        analysis_text = f"""## Analysis to Implement
Name: {analysis.get('name', 'Unknown')}
Section: {analysis.get('section', '')}
Outcome: {analysis.get('outcome', {}).get('plan_label', '')}
Exact outcome text: {analysis.get('outcome', {}).get('exact_text', '')}
Estimand: {analysis.get('estimand', '')}
Hypothesis test: {analysis.get('hypothesis_test', '')}
Statistical method: {analysis.get('statistical_method', {})}
Exclusion criteria: {analysis.get('exclusion_criteria', [])}
Other notes: {analysis.get('other_notes', [])}
Assumptions: {analysis.get('assumptions', [])}"""
    else:
        analysis_text = f"""## Analysis Specification
{spec}"""

    return f"""You are a research analyst with the following background:

## Analyst Background
{archetype.background}

{analysis_text}

## Data Inventory
{data_inventory}

## Available Columns in Data
{column_list}

## Data File
The data is available at: {data_path}

## Task
Write a self-contained Python script that implements the analysis specification.

The script must:
1. Read the data from {data_path} (CSV format).
2. Implement the analysis exactly as specified.
3. Handle missing data, exclusions, covariates, and standard errors as specified.
4. Compute the estimate, standard error, p-value, confidence interval, and N.
5. Print a JSON object to stdout with these exact fields:
   - "estimate": float
   - "standard_error": float
   - "p_value": float
   - "n_analytic": int
   - "confidence_interval": [float, float]
   - "model_summary": string

## Rules
- Always include BOTH treatment and control groups.
- The treatment variable is binary (0=control, 1=treatment).
- When accessing coefficients or standard errors from a fitted model, use label-based indexing by NAME (e.g., model.params['treatment']), not integer positional indexing.
- Use ONLY column names from the Available Columns list above. Do NOT invent column names.
- Before using any column name, verify it exists in the Available Columns list. If a variable from the analysis spec does not exist in the data, substitute the most appropriate available column.
- After writing your code, review it for: undefined variables, missing required output fields, and integer positional indexing on model results.
- Handle missing data by dropping rows with missing values in model variables.
- Apply ALL exclusion criteria before fitting.
- The confidence_interval should be [lower, upper] for a 95% interval.
- Import every module you use.

## Model Summary Requirement
- Include a model_summary string in the output.
- Wrap model.summary().as_text() in a try/except. If it crashes (e.g., on singular matrices), set model_summary to a simple descriptive string like "Model summary unavailable due to singular matrix".

## Constraints
- Only use these imports: pandas, numpy, statsmodels, scipy, json, math.
- Do not write any files.
- Do not make network requests.
- Do not spawn subprocesses.
- Use only the data file provided at {data_path}.
- Print ONLY the JSON result object to stdout. No other print statements.
- Return ONLY the Python code. No markdown fences, no commentary.
"""
