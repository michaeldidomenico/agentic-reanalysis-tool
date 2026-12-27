"""Canonical Analysis Spec: structured bridge between plan extraction and code generation."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from openai import OpenAI
from pydantic import BaseModel, Field

from reanalysis_tool.config import Config

# ---------------------------------------------------------------------------
# Canonical Analysis Spec Models
# ---------------------------------------------------------------------------

class ExclusionRule(BaseModel):
    """A single inclusion/exclusion criterion mapped to an actual data column."""
    description: str = Field(description="Human-readable description of the rule")
    column: str = Field(description="Column name in the data file this rule applies to")
    operation: str = Field(
        description="Filter operation, e.g. '== 1', '>= 0', '.notna()', 'isin([...])'"
    )
    estimated_rows_affected: int | None = Field(
        default=None, description="Approximate rows removed (filled after profiling)"
    )


class VariableTransform(BaseModel):
    """A transformation applied to a raw column before modelling."""
    source_column: str
    target_name: str
    transformation: str = Field(
        description="Description of transform, e.g. 'log(x+1)', 'factor-coded', 'z-scored'"
    )


class EstimandSpec(BaseModel):
    """One estimand/target the analysis must estimate."""
    outcome_column: str = Field(description="Dependent variable — must exist in data profile")
    treatment_column: str = Field(
        default="", description="Primary independent variable or regressor"
    )
    model_family: str = Field(
        description="Model type: OLS, logistic, mixed-effects, survival, etc."
    )
    covariates: list[str] = Field(
        default_factory=list, description="Control variables to include in the model"
    )
    fixed_effects: list[str] = Field(
        default_factory=list, description="Fixed-effect groupings, if any"
    )
    vcov_type: str = Field(
        default="nonrobust",
        description="Variance estimator: nonrobust, HC1, HC2, HC3, cluster",
    )
    cluster_variable: str | None = Field(
        default=None, description="Cluster variable when vcov_type == 'cluster'"
    )
    exclusion_rules: list[ExclusionRule] = Field(default_factory=list)
    transformations: list[VariableTransform] = Field(default_factory=list)
    notes: str = ""


class AnalysisSpec(BaseModel):
    """Complete canonical analysis specification for one run."""
    schema_version: str = "1.0"
    spec_id: str = ""
    plan_id: str = ""
    estimands: list[EstimandSpec] = Field(min_length=1)
    primary_outcome: str = Field(
        description="The main outcome column used for classification"
    )
    decision_notes: list[str] = Field(
        default_factory=list,
        description="Ambiguities resolved during spec extraction",
    )

    # Helper: collect every column referenced across all estimands
    @property
    def required_columns(self) -> set[str]:
        cols: set[str] = set()
        for est in self.estimands:
            if est.outcome_column:
                cols.add(est.outcome_column)
            if est.treatment_column:
                cols.add(est.treatment_column)
            cols.update(est.covariates)
            cols.update(est.fixed_effects)
            if est.cluster_variable:
                cols.add(est.cluster_variable)
            for rule in est.exclusion_rules:
                if rule.column:
                    cols.add(rule.column)
            for tr in est.transformations:
                if tr.source_column:
                    cols.add(tr.source_column)
        return cols

    def model_dump_json_pretty(self) -> str:
        return self.model_dump_json(indent=2)


# ---------------------------------------------------------------------------
# Spec Extraction via LLM
# ---------------------------------------------------------------------------

_SPEC_EXTRACTION_SYSTEM = """You are a research methods compiler. Your job is to translate an \
unstructured analysis plan (in markdown) plus a deterministic data profile into a strict \
JSON analysis specification.

Rules:
1. Every column you reference MUST appear in the data profile's available columns. If the plan \
mentions a column not in the data profile, note it in decision_notes and pick the closest match.
2. Be explicit about exclusion rules — map each to a real column and concrete operation.
3. If the plan is ambiguous about model family, default to "OLS" for continuous outcomes \
and "logistic" for binary outcomes. Note ambiguity in decision_notes.
4. If the plan mentions robust standard errors but doesn't specify which kind, use "HC2".
5. Return ONLY valid JSON matching the AnalysisSpec schema — no markdown fences, no commentary."""


def _extract_json_from_response(text: str) -> str:
    """Strip markdown code fences and extract JSON payload."""
    text = text.strip()
    if text.startswith("```"):
        first_nl = text.index("\n")
        text = text[first_nl:]
    text = text.removesuffix("```")
    return text.strip()


def extract_analysis_spec(
    config: Config,
    plan_extraction: str,
    data_inventory: dict[str, Any],
    data_profile: str,
    plan_id: str = "",
    spec_id: str = "",
) -> tuple[AnalysisSpec, dict[str, Any]]:
    """Ask the LLM to compile plan + data profile into a canonical AnalysisSpec.

    Returns (spec, usage_info).
    """
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise OSError("OPENROUTER_API_KEY is not set.")

    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)

    user_content = f"""## Plan Extraction (markdown)
{plan_extraction}

## Data Inventory (JSON)
{json.dumps(data_inventory, indent=2)}

## Data Profile (markdown)
{data_profile}
"""

    max_retries = 3
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=config.llm.plan_model,
                temperature=0.0,
                max_tokens=config.llm.max_tokens,
                messages=[
                    {"role": "system", "content": _SPEC_EXTRACTION_SYSTEM},
                    {"role": "user", "content": user_content},
                ],
            )
            usage = _usage_from_response(response, config.llm.plan_model)
            content = response.choices[0].message.content or ""
            content = _extract_json_from_response(content)
            data = json.loads(content)
            spec = AnalysisSpec.model_validate(data)
            if plan_id:
                spec.plan_id = plan_id
            if spec_id:
                spec.spec_id = spec_id
            return spec, usage
        except Exception as exc:
            if attempt < max_retries - 1:
                continue
            raise OSError(f"Analysis spec extraction failed after {max_retries} attempts.") from exc

    raise RuntimeError("Unreachable")  # appease type checker


def _usage_from_response(response, model: str) -> dict[str, Any]:
    usage = response.usage or {}
    if isinstance(usage, dict):
        return {
            "prompt_tokens": usage.get("prompt_tokens", 0) or 0,
            "completion_tokens": usage.get("completion_tokens", 0) or 0,
            "total_tokens": usage.get("total_tokens", 0) or 0,
            "cost": usage.get("cost", 0.0) or 0.0,
            "cost_currency": "USD",
            "model": model,
        }
    return {
        "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
        "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
        "total_tokens": getattr(usage, "total_tokens", 0) or 0,
        "cost": getattr(usage, "cost", 0.0) or 0.0,
        "cost_currency": "USD",
        "model": model,
    }


def save_spec(spec: AnalysisSpec, workspace: Path) -> Path:
    """Write the analysis spec to workspace/work/analysis_spec.json."""
    work_dir = workspace / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    path = work_dir / "analysis_spec.json"
    path.write_text(spec.model_dump_json(indent=2), encoding="utf-8")
    return path


def load_spec(workspace: Path) -> AnalysisSpec:
    """Read a previously saved analysis spec."""
    path = workspace / "work" / "analysis_spec.json"
    if not path.exists():
        raise FileNotFoundError(f"No analysis spec found at {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    return AnalysisSpec.model_validate(data)
