"""Result validation and spec-to-code auditing."""
from __future__ import annotations

import ast
import math
from typing import Any

from pydantic import BaseModel, Field, field_validator

# ---------------------------------------------------------------------------
# Pydantic-enforced result schemas
# ---------------------------------------------------------------------------

class StandardizedEffect(BaseModel):
    """Optional standardized effect size metadata."""
    type: str = "cohens_d"
    value: float | None = None
    definition: str = ""


class ResultRecord(BaseModel):
    """One estimand result — exactly what generated code must emit per row."""
    outcome: str
    estimate: float
    standard_error: float
    p_value: float
    n_analytic: int = Field(ge=1)
    confidence_interval: list[float] = Field(min_length=2, max_length=2)
    model_summary: str = ""
    estimand: str = ""
    decision_notes: list[str] = []
    standardized_effect: StandardizedEffect | None = None

    @field_validator("decision_notes", mode="before")
    @classmethod
    def _coerce_decision_notes(cls, value: object) -> object:
        """Accept a bare string (or null) and normalize to a list of strings."""
        if value is None:
            return []
        if isinstance(value, str):
            return [value]
        return value

    @field_validator("outcome", "model_summary", "estimand", mode="before")
    @classmethod
    def _coerce_text_fields(cls, value: object) -> str:
        """Coerce non-string metadata (numbers, null, dicts) to a string.

        Agents occasionally emit e.g. a numeric ``model_summary``; that should not
        fail schema validation for an otherwise-valid result.
        """
        if value is None:
            return ""
        if isinstance(value, str):
            return value
        return str(value)

    def check_finite(self) -> tuple[bool, str]:
        for field_name in ("estimate", "standard_error", "p_value"):
            val = getattr(self, field_name)
            if math.isnan(val) or not math.isfinite(val):
                return False, f"{field_name} is NaN or Inf"
        if self.standard_error == 0:
            return False, "standard_error is zero"
        ci = self.confidence_interval
        if ci[0] > ci[1]:
            return False, f"confidence_interval lower ({ci[0]}) > upper ({ci[1]})"
        return True, ""


class RunResults(BaseModel):
    """Wrapped results output from one analysis run."""
    schema_version: str = "1.0"
    run_id: str = ""
    primary_results: list[ResultRecord] = Field(default_factory=list)
    conclusion_classification: str = "null"
    execution_time_seconds: float = 0.0
    llm_calls: int = 0
    llm_tokens: int = 0
    llm_cost: float = 0.0
    error: str | None = None


# ---------------------------------------------------------------------------
# Spec-audit: compare generated code against the canonical spec
# ---------------------------------------------------------------------------

# What a plan summary may say about standard errors that the audit can check:
# robust ones of no named kind, or one of the named robust kinds.
_ASKS_FOR_ROBUST = {"robust", "hc0", "hc1", "hc2", "hc3", "cluster"}
# What an agent's code passes to statsmodels as `cov_type` for a robust kind.
_ROBUST_IN_CODE = {"hc0", "hc1", "hc2", "hc3", "cluster", "hac"}


class AuditFinding(BaseModel):
    severity: str = "warning"  # "critical" or "warning"
    message: str
    spec_item: str = ""
    code_evidence: str = ""


def audit_spec_vs_code(spec_dict: dict[str, Any], code_str: str) -> list[AuditFinding]:
    """Compare an AnalysisSpec (as dict) against generated code for silent drift.

    The audit checks that the code names each column of the spec and, where the
    spec asks for robust standard errors, that the code asks for some robust
    kind.  It does not check the estimator, and it does not check which robust
    kind the code uses.

    Returns a list of findings. Empty list means clean.
    """
    findings: list[AuditFinding] = []
    estimands = spec_dict.get("estimands", [])
    if not estimands and spec_dict.get("analyses_left_out"):
        # The summary says why no analysis can be done.  That is the model's
        # finding about the data, and there is nothing to compare the code with.
        return findings
    if not estimands:
        findings.append(AuditFinding(
            severity="critical", message="No estimands defined in spec.",
        ))
        return findings

    try:
        tree = ast.parse(code_str)
    except SyntaxError:
        findings.append(AuditFinding(
            severity="critical", message="Generated code has syntax errors; cannot audit.",
        ))
        return findings

    # Collect string constants appearing in the AST (potential column refs)
    string_consts: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            string_consts.add(node.value)
        # Also catch df['colname'] style subscripts
        if (isinstance(node, ast.Subscript)
                and isinstance(node.slice, ast.Constant)
                and isinstance(node.slice.value, str)):
            string_consts.add(node.slice.value)

    for est in estimands:
        outcome = est.get("outcome_column", "")
        treatment = est.get("treatment_column", "")
        covariates = est.get("covariates", [])
        fixed_effects = est.get("fixed_effects", [])
        vcov = est.get("vcov_type")

        if outcome and outcome not in string_consts:
            findings.append(AuditFinding(
                severity="critical",
                message=f"Outcome '{outcome}' from spec does not appear in generated code.",
                spec_item=f"outcome_column={outcome}",
            ))

        if treatment and treatment not in string_consts:
            findings.append(AuditFinding(
                severity="warning",
                message=f"Treatment '{treatment}' from spec does not appear in generated code.",
                spec_item=f"treatment_column={treatment}",
            ))

        for cov in covariates:
            if cov and cov not in string_consts:
                findings.append(AuditFinding(
                    severity="warning",
                    message=f"Covariate '{cov}' from spec is missing in generated code.",
                    spec_item=f"covariate={cov}",
                ))

        for fe in fixed_effects:
            if fe and fe not in string_consts:
                findings.append(AuditFinding(
                    severity="warning",
                    message=f"Fixed effect '{fe}' from spec is missing in generated code.",
                    spec_item=f"fixed_effect={fe}",
                ))

        # Standard errors.  The audit asks one thing: where the plan asks for
        # robust standard errors, of a named kind or of none, does the code
        # ask for some robust kind?  It does not tell one robust kind from
        # another, so code with HC3 passes under a plan that asks for HC2.
        # A summary that says "not stated", or says nothing, made no
        # commitment, and no choice of the agent can contradict it.  For
        # "nonrobust" and for a kind that the tool does not know ("wild
        # bootstrap") the audit cannot say which code would satisfy the plan.
        # In all those cases there is no finding.
        asked = vcov.strip().lower() if isinstance(vcov, str) else ""
        # Whole string constants are compared, not letters anywhere in the
        # code: a comment, a column named "cluster_size" and "nonrobust" are
        # no request for a robust kind.
        code_asks_for_robust = any(text.lower() in _ROBUST_IN_CODE for text in string_consts)
        if asked in _ASKS_FOR_ROBUST and not code_asks_for_robust:
            findings.append(AuditFinding(
                severity="warning",
                message=(
                    f"Spec requests vcov_type='{vcov}' but the code asks for no "
                    "robust kind of standard error."
                ),
                spec_item=f"vcov_type={vcov}",
            ))

    return findings


# ---------------------------------------------------------------------------
# Post-execution validation helpers
# ---------------------------------------------------------------------------

def validate_run_output_lenient(
    raw_output: Any,
) -> tuple[list[ResultRecord], list[str]]:
    """Per-record validation: keep valid records, drop invalid ones.

    This lets a run survive a malformed *secondary* outcome while still
    requiring at least one valid record. Returns ``(records, dropped)`` where
    ``dropped`` describes each record that was discarded.
    """
    if isinstance(raw_output, dict):
        raw_output = [raw_output]

    records: list[ResultRecord] = []
    dropped: list[str] = []

    if not isinstance(raw_output, list) or not raw_output:
        return [], ["Empty or non-list result output."]

    for i, item in enumerate(raw_output):
        try:
            record = ResultRecord.model_validate(item)
        except Exception as exc:  # noqa: BLE001 - report and drop
            dropped.append(f"Result[{i}] failed schema validation: {exc}")
            continue
        ok, reason = record.check_finite()
        if not ok:
            dropped.append(f"Result[{i}] sanity check: {reason}")
            continue
        records.append(record)

    return records, dropped
