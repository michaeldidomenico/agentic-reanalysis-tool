"""Canonical Analysis Spec: structured bridge between plan extraction and code generation."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from openai import OpenAI
from pydantic import BaseModel, Field, field_validator, model_validator

from reanalysis_tool.config import Config
from reanalysis_tool.planned_hypotheses import (
    HYPOTHESES_RULE,
    HYPOTHESIS_FORM,
    NOT_STATED,
    PlannedHypothesis,
    read_hypotheses,
)
from reanalysis_tool.stated_methods import fill_what_the_reply_left_out

# ---------------------------------------------------------------------------
# Canonical Analysis Spec Models
# ---------------------------------------------------------------------------

class ExclusionRule(BaseModel):
    """One statement of the plan that the researchers will exclude some observations.

    Rule 2 of the instructions says what the model writes in each field.
    """
    description: str = Field(description="The statement, in the plan's words")
    # Not always the name of a column.  The plan states every exclusion that is
    # listed, so "not stated" is never written here: an analyst agent reads
    # "not stated" as leave to choose, and could then skip the exclusion.
    column: str = Field(
        description=(
            "The column of the data that the statement uses; 'several columns' if it uses "
            "more than one, 'no column' if it uses none"
        )
    )
    operation: str = Field(
        description=(
            "The condition on that column that marks a row for exclusion, e.g. '< 18'; the "
            "plan's whole condition in the plan's words when 'column' names no single column"
        )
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

    @field_validator("outcome_column")
    @classmethod
    def _outcome_is_named(cls, value: str) -> str:
        # A model with no column for an outcome lists the analysis in
        # AnalysisSpec.analyses_left_out.  A blank name here would be an analysis
        # that is neither done nor explained.
        if not value.strip():
            raise ValueError("outcome_column is blank")
        return value

    treatment_column: str = Field(
        default="", description="Primary independent variable or regressor"
    )
    # Where the plan is silent both fields below say "not stated".  The tool
    # supplies no estimator and no kind of standard error: each analyst agent
    # chooses, and the variation among their choices is studied.
    model_family: str = Field(
        default=NOT_STATED,
        description="The estimator that the plan states, in the plan's words, or 'not stated'",
    )
    covariates: list[str] = Field(
        default_factory=list, description="Control variables to include in the model"
    )
    fixed_effects: list[str] = Field(
        default_factory=list, description="Fixed-effect groupings, if any"
    )
    vcov_type: str = Field(
        default=NOT_STATED,
        description=(
            "The kind of standard error that the plan states; 'robust' if the plan asks "
            "for robust standard errors of no named kind; 'not stated' if it says nothing"
        ),
    )
    cluster_variable: str | None = Field(
        default=None, description="Cluster variable when vcov_type == 'cluster'"
    )
    exclusion_rules: list[ExclusionRule] = Field(default_factory=list)
    transformations: list[VariableTransform] = Field(default_factory=list)
    notes: str = ""


class LeftOutAnalysis(BaseModel):
    """An analysis of the plan that cannot be done with these data, and why."""
    analysis: str = Field(description="The analysis, in the plan's own words")
    reason: str = Field(description="Why the data do not allow it")

    @field_validator("analysis", "reason")
    @classmethod
    def _is_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("an analysis that is left out needs a name and a reason")
        return value


class AnalysisSpec(BaseModel):
    """Complete canonical analysis specification for one run."""
    schema_version: str = "1.0"
    spec_id: str = ""
    plan_id: str = ""
    estimands: list[EstimandSpec] = Field(default_factory=list)
    primary_outcome: str = Field(
        default="", description="The main outcome column used for classification"
    )
    analyses_left_out: list[LeftOutAnalysis] = Field(
        default_factory=list,
        description="Analyses of the plan that the data do not allow, each with a reason",
    )

    hypotheses: list[PlannedHypothesis] | None = Field(
        default=None,
        description="The plan's hypotheses and planned tests; None if the model sent no list",
    )
    hypotheses_note: str = Field(
        default="", description="What the tool repaired in the list of hypotheses"
    )

    @model_validator(mode="before")
    @classmethod
    def _repair_the_hypotheses(cls, data: Any) -> Any:
        # A faulty list of hypotheses must not cost the agents the rest of the
        # summary, so it is repaired here and never refused.  A saved summary is
        # already repaired: reading it repairs nothing, and the note that was
        # saved with it is kept.
        if not isinstance(data, dict):
            return data
        hypotheses, note = read_hypotheses(data.get("hypotheses"))
        saved_note = data.get("hypotheses_note")
        if not note and isinstance(saved_note, str):
            note = saved_note
        return {**data, "hypotheses": hypotheses, "hypotheses_note": note}

    @model_validator(mode="after")
    def _holds_an_analysis_or_a_reason(self) -> AnalysisSpec:
        # A summary with no analysis is of use only if it says why.  Without a
        # reason nobody could tell it from a failure of the model.
        if not self.estimands and not self.analyses_left_out:
            raise ValueError("the summary holds no analysis and gives no reason")
        return self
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
    show only the values themselves, keeping the context window small.  Each
    file keeps ``total_rows`` and ``rows_used`` exactly as the summary gives them,
    and each column keeps ``nunique_file`` and ``missing_rows_file``.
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
                # The two numbers computed from every row, passed on as the
                # summary gives them.  A summary without them raises KeyError
                # here: the sampled number in their place would tell the model
                # that a column is constant in the file when only the sample is.
                "nunique_file": col["nunique_file"],
                "missing_rows_file": col["missing_rows_file"],
                "sample_values": flat_vals,
            })
        light_files.append({
            "filename": fi["filename"],
            "format": fi["format"],
            "total_rows": fi["total_rows"],
            # Passed on as the summary reports it.  The model compares the two
            # numbers to learn whether the summary shows every row of the file.
            "rows_used": fi["rows_used"],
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
    "required": ["estimands", "primary_outcome", "analyses_left_out", "hypotheses"],
    "additionalProperties": False,
    "properties": {
        "schema_version": {"type": "string"},
        "spec_id": {"type": "string"},
        "plan_id": {"type": "string"},
        "primary_outcome": {"type": "string"},
        "decision_notes": {"type": "array", "items": {"type": "string"}},
        "hypotheses": {"type": "array", "items": HYPOTHESIS_FORM},
        "analyses_left_out": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["analysis", "reason"],
                "additionalProperties": False,
                "properties": {
                    "analysis": {"type": "string"},
                    "reason": {"type": "string"},
                },
            },
        },
        "estimands": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["outcome_column", "model_family", "vcov_type"],
                "additionalProperties": False,
                "properties": {
                    "outcome_column": {"type": "string"},
                    "treatment_column": {"type": "string"},
                    "model_family": {"type": "string"},
                    "covariates": {"type": "array", "items": {"type": "string"}},
                    "fixed_effects": {"type": "array", "items": {"type": "string"}},
                    # Any text, not a list of kinds: a plan may name HAC, CR2
                    # or a bootstrap, and a silent plan gets "not stated".
                    "vcov_type": {"type": "string"},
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

# Jake Bowers read and approved this text on 2026-12-31, and tests/approved_rules.py
# holds a copy that the tests compare it with.  Change no word of it without him.
# A blank line ends each paragraph and each rule, and the model is sent those blank
# lines.  A line that ends in a backslash runs on into the next.  Rule 6 holds a
# long dash, written \u2014.  Rule 9 follows from planned_hypotheses.py.
_SPEC_EXTRACTION_SYSTEM = """\
You read the pre-analysis plan of a study and a summary of the study's data files. Your job is \
to record what the plan commits the researchers to: the analyses, the hypotheses, and the tests \
of those hypotheses. You write the record as one JSON object that follows the JSON schema you \
are given. The rules below say what to write in each field of that object.

Whatever you record from the plan, record it in the plan's own words wherever the plan gives \
them. Some rules below give a list of values. For those fields, write one of the listed values. \
When you interpret the plan, quote the words of the plan that support your interpretation in the \
field named "decision_notes", and say which outcome or hypothesis the quotation is about.

Rules:

1. Where a field asks for a column, write only the name of a column that appears in the schema \
summary. There is one exception: for an outcome that the researchers combine from several \
columns, write the plan's name for the outcome in "outcome_column", as rule 7 describes. To find \
the column for a variable of the plan, first use the files that describe the data, if any are \
given: they say what each column measures. If the files that describe the data do not provide \
sufficient guidance, and the plan does not say which column in the data files represents which \
variable, look for the best column yourself. A similar name is a reason to consider a column, \
not a reason to choose it. Do not choose a column before you have compared it with what the plan \
says about the variable. The schema summary gives the column's type, its "nunique_file" and its \
sample values. For example, the plan may describe a binary variable. If "nunique_file" is then \
above 2, do not choose the column for its name. Sometimes neither the plan nor those files say \
which column holds a variable. If you then choose the column yourself, write which column you \
chose and why in the field named "decision_notes". If no column fits the outcome or the \
treatment, leave that analysis out, as rule 7 says. Do the same if no column fits a variable \
that the plan's design requires. If no column fits a covariate, keep the analysis. Leave that \
covariate out of "covariates", and say so in the field named "decision_notes".

2. If the plan says that the researchers will exclude some observations, write one item in the \
field named "exclusion_rules" for each such statement, under the estimand that it applies to. In \
"description" use the plan's words. In "column" write the name of the column of the data that \
the statement uses. In "operation" write the exact condition on that column that marks a row for \
exclusion, for example "< 18" for a plan that excludes respondents under 18. If the statement \
uses more than one column, write "several columns" in "column". If it uses no column of the \
data, write "no column" there. Then write the plan's whole condition in "operation". Use the \
plan's words.

3. In the field named "model_family", write the estimator that the plan states for each \
estimand, in the plan's words. If the plan states none, write exactly "not stated". The \
estimator need not be a regression model. It can be a calculation. For example, a difference of \
means, used to estimate the average treatment effect, is a simple calculation that belongs in \
the "model_family" field.

4. In the field named "vcov_type", write the kind of standard error that the plan states: \
"nonrobust", "HC0", "HC1", "HC2", "HC3" or "cluster". If the plan's standard error is not on \
this list, write the words that the plan uses for it. If the plan asks for robust standard \
errors and does not say which kind, write "robust". If the plan says nothing about standard \
errors, write exactly "not stated".

5. Create **one separate estimand entry for each outcome or analysis** of the plan that these \
data allow. Rule 7 says what to do with analyses mentioned in the plan but not possible given \
the provided data. Even when multiple outcomes share the same approach to estimation, \
covariates, and representation of design features like fixed effects or random effects or \
weights, each must be its own object in the array of the field named "estimands". Never collapse \
multiple outcomes into a single estimand or bury secondary outcomes in the field named "notes". \
In each estimand entry, write the column of the outcome in "outcome_column" and the column of \
the treatment in "treatment_column". In "covariates" list the columns of the covariates that the \
plan states for this analysis. Add no covariate that the plan does not state. If the plan says \
that the analysis includes fixed effects, for example for blocks, list the columns of those \
fixed effects in "fixed_effects". In "cluster_variable" write the column that records the \
cluster of each unit, if the plan says that the units were assigned in clusters or that the \
standard errors are clustered. Otherwise write null there. Find the analysis that the plan calls \
primary. Write its "outcome_column" in the field named "primary_outcome". If the plan calls no \
analysis primary, write the "outcome_column" of the first estimand, and say in the field named \
"decision_notes" that the plan stated no primary outcome.

6. Return ONLY valid JSON matching the provided JSON schema \u2014 no commentary.

7. If an analysis of the plan cannot be done with these data, do not list it in the field named \
"estimands". List it in the field named "analyses_left_out" instead: describe the analysis in \
the plan's words and give the reason. Leave an analysis out when the data have no column for the \
outcome, no column for the treatment, or no column for a variable that the plan's design \
requires. The column that records the block or stratum of each unit in a blocked design is such \
a variable. So is the column that records the cluster of each unit in a cluster-randomized \
design. Do not put a column that measures something else in the place of a missing column. Also \
leave an analysis out when its outcome or its treatment has the same value in every row of the \
data file. Some plans say that the researchers will combine several columns into one outcome, \
such as an index or a sum. Do not leave such an analysis out if the data have those columns. In \
"outcome_column" write the plan's name for the outcome. In the field named "transformations" \
write one item for each of those columns. In "source_column" write the column. In "target_name" \
write the plan's name for the outcome. In "transformation" write the plan's words for how the \
researchers build the outcome. If no analysis can be done, return an empty list for "estimands" \
and an empty string for the field named "primary_outcome". If every analysis can be done, return \
an empty list for "analyses_left_out".

8. For each column, the schema summary gives two numbers that are computed from every row of the \
file. "nunique_file" is the number of distinct values in the column, not counting missing \
values. "missing_rows_file" is the number of rows in which the column has no value. The summary \
also gives "missing_pct", "nunique_sample" and "sample_values" for each column. Those three are \
computed only from the rows counted in "rows_used": the first 10 rows of the file and a random \
sample of the other rows. A value that is rare in the file may be absent from the sample values. \
So use "nunique_file" and "missing_rows_file", not the sample values, when you decide how many \
values a column takes, for example whether it is binary. Use them also when you decide whether a \
column has the same value in every row, as rule 7 asks. A column has the same value in every row \
when "nunique_file" is 1 and "missing_rows_file" is 0. Sometimes "nunique_file" is 1 and \
"missing_rows_file" is above 0. Then some rows of the column hold one value and the other rows \
hold nothing. You do not know the value of the rows that hold nothing. The plan may say that an \
empty cell records a second value. A file that describes the data may say so too. If neither \
does, the column has only one known value. Rule 7 says what to do when the outcome or the \
treatment has the same value in every row. Do that for this column, and write both numbers in \
the reason that you give.

""" + HYPOTHESES_RULE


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
        data_heading = (
            '## Data Schema Summary ("nunique_file" and "missing_rows_file" from every row; '
            'the other numbers from "rows_used" of the "total_rows" rows of each file)\n'
        )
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
            if isinstance(data, dict):
                # The note is the tool's account of its own repairs.  A model
                # service that does not enforce the form could send one.
                data.pop("hypotheses_note", None)
            # Here and not in the classes above: those also read a summary
            # file saved earlier, and such a file is not to be rewritten.
            data = fill_what_the_reply_left_out(data)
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
