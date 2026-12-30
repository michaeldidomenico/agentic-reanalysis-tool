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
# Helpers for compact LLM input
# ---------------------------------------------------------------------------

_MAX_PLAN_CHARS = 8000  # Cap plan text sent to LLM at ~2k tokens
_SPEC_OUTPUT_TOKENS = 16384  # Generous budget for structured JSON output


def _truncate_plan(text: str, limit: int = _MAX_PLAN_CHARS) -> str:
    """Truncate long plan text while preserving beginning sections."""
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit("\n", 1)[0]
    return cut + "\n\n[plan text truncated; remaining content not shown]"


def format_schema_summary(schema: dict[str, Any]) -> str:
    """Render a :func:`data_inventory.compact_schema_summary` as compact JSON
    suitable for LLM prompts (~200-500 tokens per file).

    Strips verbose ``count`` sub-keys from sample_values so categorical columns
    show only the values themselves, keeping the context window small.
    """
    light_files = []
    for fi in schema.get("files", []):
        light_cols = []
        for col in fi.get("columns", []):
            samples = col.get("sample_values", [])
            flat_vals = [
                s["value"] if isinstance(s, dict) and "value" in s else s
                for s in samples
            ]
            light_cols.append({
                "name": col["name"],
                "dtype": col["dtype"],
                "missing_pct": col["missing_pct"],
                "nunique_sample": col["nunique_sample"],
                "sample_values": flat_vals,
            })
        light_files.append({
            "filename": fi["filename"],
            "format": fi["format"],
            "total_rows": fi["total_rows"],
            "columns": light_cols,
        })
    return json.dumps({"n_files": schema.get("n_files"), "files": light_files}, indent=2)


def _is_compact_schema(data: dict[str, Any]) -> bool:
    """Detect whether *data* came from :func:`compact_schema_summary` (new path)
    versus the legacy full :class:`DataInventory` dump."""
    if "files" not in data:
        return False
    first = data["files"][0] if data["files"] else {}
    return "filename" in first


# ---------------------------------------------------------------------------
# OpenAI json_schema definition for enforced structured output
# ---------------------------------------------------------------------------

_SPEC_JSON_SCHEMA = {
    "type": "object",
    "required": ["estimands", "primary_outcome"],
    "additionalProperties": False,
    "properties": {
        "schema_version": {"type": "string"},
        "spec_id": {"type": "string"},
        "plan_id": {"type": "string"},
        "primary_outcome": {"type": "string"},
        "decision_notes": {"type": "array", "items": {"type": "string"}},
        "estimands": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "required": ["outcome_column", "model_family"],
                "additionalProperties": False,
                "properties": {
                    "outcome_column": {"type": "string"},
                    "treatment_column": {"type": "string"},
                    "model_family": {"type": "string"},
                    "covariates": {"type": "array", "items": {"type": "string"}},
                    "fixed_effects": {"type": "array", "items": {"type": "string"}},
                    "vcov_type": {
                        "type": "string",
                        "enum": ["nonrobust", "HC0", "HC1", "HC2", "HC3", "cluster"],
                    },
                    "cluster_variable": {"type": ["string", "null"]},
                    "exclusion_rules": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["description", "column", "operation"],
                            "additionalProperties": False,
                            "properties": {
                                "description": {"type": "string"},
                                "column": {"type": "string"},
                                "operation": {"type": "string"},
                                "estimated_rows_affected": {"type": ["integer", "null"]},
                            },
                        },
                    },
                    "transformations": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["source_column", "target_name", "transformation"],
                            "additionalProperties": False,
                            "properties": {
                                "source_column": {"type": "string"},
                                "target_name": {"type": "string"},
                                "transformation": {"type": "string"},
                            },
                        },
                    },
                    "notes": {"type": "string"},
                },
            },
        },
    },
}

# ---------------------------------------------------------------------------
# Spec Extraction via LLM
# ---------------------------------------------------------------------------

_SPEC_EXTRACTION_SYSTEM = """You are a research methods compiler. Your job is to translate an \
unstructured analysis plan (in markdown) plus a deterministic data schema summary into a strict \
JSON analysis specification.

Rules:
1. Every column you reference MUST appear in the schema summary's available columns. To find \
the column for a variable of the plan, first use the files that describe the data, if any are \
given: they say what each column measures. If they do not settle it, and the plan does not name \
the column, look for the best column yourself. A similar name is a reason to consider a column, \
not a reason to choose it. Compare the column's type and sample values in the schema summary \
with what the plan says about the variable. If the plan describes a binary variable and the \
column is not binary, or the files say that the column measures something else, do not choose \
the column for its name. Record each such choice and its reason in decision_notes. If no column \
fits, leave that analysis out of the estimands, and say in decision_notes which variable of the \
plan has no column in the data.
2. Be explicit about exclusion rules — map each to a real column and concrete operation.
3. If the plan is ambiguous about model family, default to "OLS" for continuous outcomes \
and "logistic" for binary outcomes. Note ambiguity in decision_notes.
4. If the plan mentions robust standard errors but doesn't specify which kind, use "HC2".
5. Create **one separate estimand entry per distinct outcome or analysis** in the plan.
   Even when multiple outcomes share the same model, covariates, and fixed effects,
   each must be its own object in the estimands array. Never collapse multiple
   outcomes into a single estimand or bury secondary outcomes in the notes field.
6. Return ONLY valid JSON matching the provided JSON schema — no commentary."""


def extract_analysis_spec(
    config: Config,
    plan_extraction: str,
    data_inventory_or_schema: dict[str, Any],
    data_profile: str = "",
    plan_id: str = "",
    spec_id: str = "",
    data_description: str = "",
) -> tuple[AnalysisSpec, dict[str, Any]]:
    """Ask the LLM to compile plan + data schema into a canonical AnalysisSpec.

    Uses OpenAI **Structured Output** (``response_format=json_schema``) so the
    model is forced to produce valid JSON on the first try.  A generous
    ``max_tokens=16384`` prevents mid-stream truncation even for complex plans.

    ``data_inventory_or_schema`` can be either:
    - A compact schema dict from :func:`data_inventory.compact_schema_summary`
      (**preferred** — lightweight, ~200-500 tokens).
    - A full DataInventory dict from :func:`data_inventory.inspect_data`
      (**legacy** — supported for backward compatibility, but may exceed context
      limits on large datasets).

    ``data_description`` is the text of the files that describe the data, from
    :func:`metadata_text.describe_data_files`, or "" if the researcher gave none.
    It goes last in the request, after the columns that it describes.

    Returns (spec, usage_info).
    """
    api_key = os.environ.get(config.llm.api_key_env)
    if not api_key:
        raise OSError(f"{config.llm.api_key_env} is not set.")

    client = OpenAI(base_url=config.llm.base_url, api_key=api_key)

    if _is_compact_schema(data_inventory_or_schema):
        data_section = format_schema_summary(data_inventory_or_schema)
        data_heading = "## Data Schema Summary (first 1000 rows sampled)\n"
    else:
        data_section = json.dumps(data_inventory_or_schema, indent=2)
        data_heading = "## Data Inventory (JSON)\n"

    plan_section = _truncate_plan(plan_extraction)

    user_content = f"""## Plan Extraction (markdown)
{plan_section}

{data_heading}{data_section}
"""
    if data_profile:
        user_content += f"\n## Data Profile (markdown)\n{data_profile}\n"
    if data_description:
        user_content += f"\n{data_description}"

    max_retries = 3
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=config.llm.plan_model,
                temperature=0.0,
                max_tokens=_SPEC_OUTPUT_TOKENS,
                messages=[
                    {"role": "system", "content": _SPEC_EXTRACTION_SYSTEM},
                    {"role": "user", "content": user_content},
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "analysis_spec", "schema": _SPEC_JSON_SCHEMA},
                },
            )
            usage = _usage_from_response(response, config.llm.plan_model)
            finish = response.choices[0].finish_reason
            content = response.choices[0].message.content or ""
            if finish != "stop" or not content.strip():
                raise OSError(f"LLM returned incomplete response (finish={finish}).")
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
    usage = response.usage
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
