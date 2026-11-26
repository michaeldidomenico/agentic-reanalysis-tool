"""Prompt fragments for spec generation."""
from __future__ import annotations

from reanalysis_tool.archetypes import ARCHETYPES


def spec_generation_prompt(plan_contract: dict, data_inventory: dict, archetype_id: str, plan_evidence: dict | None = None) -> str:
    archetype = ARCHETYPES[archetype_id]
    evidence_section = ""
    if plan_evidence:
        evidence_section = f"\n## Plan Evidence (for faithfulness audit)\n{plan_evidence}\n"

    return f"""You are a research analyst following the {archetype.label} approach.

## Analysis Plan Contract
{plan_contract}
{evidence_section}
## Data Inventory
{data_inventory}

## Archetype Guidance
{archetype.guidance}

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
- Use ONLY the plan contract, plan evidence, and data inventory provided above.
- Do not reference files outside the workspace input directory.
- Map variables to files and sheets explicitly.
- The planned_analyses array must include EVERY test or reported result specified in the plan. Include primary analyses, sensitivity analyses, exploratory analyses, and subgroup analyses.
- For each planned analysis, include ALL exclusion criteria that apply to that specific analysis.
- Use the exact_text fields from plan_evidence wherever possible to ensure faithful reproduction.
- The decision_audit array must document EVERY researcher degree of freedom you faced when constructing the analysis spec. For each decision, list the plan constraint, archetype guidance, options considered, your choice, rationale, and any relevant data evidence.
- If any mapping is ambiguous, leave it to the evaluator and note it in assumptions or other_notes.
- Return ONLY valid JSON. No markdown fences, no commentary.
"""
