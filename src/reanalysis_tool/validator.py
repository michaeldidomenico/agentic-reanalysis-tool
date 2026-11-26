"""Rule-based validation of analysis specs."""
from __future__ import annotations

from pathlib import Path

from reanalysis_tool.config import Config


class ValidationResult:
    def __init__(self, status: str, warnings: list[str], errors: list[str]) -> None:
        self.status = status
        self.warnings = warnings
        self.errors = errors

    @property
    def accepted(self) -> bool:
        return self.status == "accepted"


def validate_spec(
    spec: dict[str, object],
    plan_contract: dict[str, object],
    data_inventory: dict[str, object],
    config: Config,
    workspace: Path,
) -> ValidationResult:
    warnings: list[str] = []
    errors: list[str] = []

    planned_analyses = spec.get("planned_analyses") or []
    if not planned_analyses:
        errors.append("No planned_analyses specified in spec.")
        return ValidationResult(status="rejected", warnings=warnings, errors=errors)

    if not spec.get("files_to_use"):
        errors.append("No files_to_use specified.")

    for analysis in planned_analyses:
        analysis_id = analysis.get("id", "unknown")
        if not analysis.get("outcome"):
            errors.append(f"Missing outcome mapping in planned analysis {analysis_id}.")
        if not analysis.get("treatment_variable"):
            errors.append(f"Missing treatment_variable mapping in planned analysis {analysis_id}.")
        if not analysis.get("hypothesis_test"):
            warnings.append(f"Planned analysis {analysis_id} has no hypothesis_test specified.")

    # Data validity
    allowed_extensions = {".csv", ".xlsx", ".xls", ".parquet"}
    for rel in spec.get("files_to_use", []):
        path = workspace / "input" / rel
        if not path.exists():
            errors.append(f"Referenced file missing in workspace: {rel}")
            continue
        if path.suffix.lower() not in allowed_extensions:
            errors.append(f"Referenced file has forbidden extension: {path.suffix}")

    if errors:
        return ValidationResult(status="rejected", warnings=warnings, errors=errors)
    return ValidationResult(status="accepted", warnings=warnings, errors=errors)
