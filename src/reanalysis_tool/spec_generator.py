"""Generate analysis specs from plan contract, data inventory, archetype, and evidence."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from openai import OpenAI

from reanalysis_tool.config import Config
from reanalysis_tool.prompts import spec_generation_prompt


def generate_spec(
    config: Config,
    workspace: Path,
    run_id: str,
    archetype_id: str,
    plan_text: str,
    data_inventory: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    spec: dict[str, Any] = {}
    usage: dict[str, Any] | None = None
    try:
        prompt = spec_generation_prompt(plan_text, data_inventory, archetype_id)

        api_key = os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            raise OSError(
                "OPENROUTER_API_KEY is not set. Cannot generate analysis spec."
            )

        client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
        )

        model = config.llm.spec_model or config.llm.model
        response = client.chat.completions.create(
            model=model,
            temperature=config.llm.temperature,
            max_tokens=config.llm.max_tokens,
            messages=[
                {"role": "system", "content": "You are a research methods assistant. Return only valid JSON."},
                {"role": "user", "content": prompt},
            ],
        )
        raw_usage = response.usage or {}
        if isinstance(raw_usage, dict):
            usage = {
                "prompt_tokens": raw_usage.get("prompt_tokens", 0) or 0,
                "completion_tokens": raw_usage.get("completion_tokens", 0) or 0,
                "total_tokens": raw_usage.get("total_tokens", 0) or 0,
                "cost": raw_usage.get("cost", 0.0) or 0.0,
                "cost_currency": "USD",
                "model": model,
            }
        else:
            usage = {
                "prompt_tokens": getattr(raw_usage, "prompt_tokens", 0) or 0,
                "completion_tokens": getattr(raw_usage, "completion_tokens", 0) or 0,
                "total_tokens": getattr(raw_usage, "total_tokens", 0) or 0,
                "cost": getattr(raw_usage, "cost", 0.0) or 0.0,
                "cost_currency": "USD",
                "model": model,
            }
        content = response.choices[0].message.content or "{}"
        content = content.strip()
        if content.startswith("```"):
            content = "\n".join(content.splitlines()[1:])
        if content.endswith("```"):
            content = "\n".join(content.splitlines()[:-1])

        try:
            spec = json.loads(content.strip())
        except json.JSONDecodeError:
            spec = {}
    except Exception: # BLE001 allowed for LLM fallback
        spec = {}

    spec.setdefault("run_id", run_id)
    spec.setdefault("archetype", archetype_id)
    spec.setdefault("plan_contract_path", "input/plan_contract.json")
    spec.setdefault("plan_evidence_path", "input/plan_evidence.yaml")
    spec.setdefault("data_inventory_path", "input/data_inventory.json")
    spec.setdefault("decision_audit", [])
    spec = _normalize_paths(spec, workspace)
    return _apply_fallback(spec, {}, data_inventory, workspace), usage


def _normalize_paths(spec: dict[str, Any], workspace: Path) -> dict[str, Any]:
    input_dir = workspace / "input"
    known_files = {p.name: str(p.relative_to(input_dir)) for p in input_dir.rglob("*") if p.is_file()}

    def normalize(value: Any) -> Any:
        if isinstance(value, str):
            name = Path(value).name
            return known_files.get(name, value)
        if isinstance(value, dict):
            return {k: normalize(v) for k, v in value.items()}
        if isinstance(value, list):
            return [normalize(v) for v in value]
        return value

    return normalize(spec)


def _apply_fallback(
    spec: dict[str, Any],
    plan_contract: dict[str, Any],
    data_inventory: dict[str, Any],
    workspace: Path,
) -> dict[str, Any]:
    files = _available_files(workspace)
    data_files = [f for f in files if f["suffix"] in {".csv", ".xlsx", ".xls", ".parquet"}]

    planned_analyses = spec.get("planned_analyses") or []
    if not planned_analyses:
        # Fallback: build one planned_analysis from top-level fields or defaults
        primary_outcome = spec.get("primary_outcome") or {}
        treatment_variable = spec.get("treatment_variable") or {}
        if not primary_outcome.get("mapped_variable"):
            primary_outcome = _fallback_primary_outcome(plan_contract, data_inventory, data_files)
        if not treatment_variable.get("mapped_variable"):
            treatment_variable = _fallback_treatment_variable(data_inventory, data_files)
        planned_analyses = [
            {
                "id": "analysis-fallback",
                "name": primary_outcome.get("plan_label", "Fallback analysis"),
                "section": "",
                "source_text": "",
                "is_primary": True,
                "outcome": {
                    "plan_label": primary_outcome.get("plan_label", ""),
                    "exact_text": primary_outcome.get("plan_label", ""),
                    "mapped_variable": primary_outcome.get("mapped_variable", ""),
                    "file": primary_outcome.get("file", data_files[0]["path"] if data_files else ""),
                    "rationale": primary_outcome.get("rationale", "Selected from fallback mapping."),
                },
                "treatment_variable": {
                    "mapped_variable": treatment_variable.get("mapped_variable", ""),
                    "file": treatment_variable.get("file", ""),
                },
                "estimand": _first(plan_contract.get("estimand"), "intent_to_treat"),
                "exclusion_criteria": [],
                "statistical_method": {
                    "model_family": _first(spec.get("model"), "difference_in_means"),
                    "covariates": _first(spec.get("covariates"), []),
                    "standard_errors": _first(spec.get("standard_errors"), "classical"),
                    "transformations": _first(spec.get("transformations"), []),
                    "exact_text": plan_contract.get("primary_method", ""),
                },
                "hypothesis_test": _first(spec.get("hypothesis_test"), "Two-sided test of no treatment effect"),
                "other_notes": [],
                "assumptions": _first(spec.get("assumptions"), []),
            }
        ]

    # Ensure each planned analysis has required fields
    for analysis in planned_analyses:
        analysis.setdefault("id", analysis.get("name", "analysis-unknown"))
        analysis.setdefault("name", analysis.get("id", "analysis-unknown"))
        analysis.setdefault("section", "")
        analysis.setdefault("source_text", "")
        analysis.setdefault("is_primary", True)
        analysis.setdefault("outcome", {})
        analysis.setdefault("estimand", "intent_to_treat")
        analysis.setdefault("hypothesis_test", "")
        analysis.setdefault("exclusion_criteria", [])
        analysis.setdefault("statistical_method", {})
        analysis.setdefault("other_notes", [])
        analysis.setdefault("assumptions", [])
        analysis.setdefault("treatment_variable", {})

        if not isinstance(analysis["statistical_method"], dict):
            analysis["statistical_method"] = {
                "model_family": str(analysis["statistical_method"]),
                "covariates": [],
                "standard_errors": "classical",
                "transformations": [],
                "exact_text": plan_contract.get("primary_method", ""),
            }
        analysis["statistical_method"].setdefault("model_family", "difference_in_means")
        analysis["statistical_method"].setdefault("covariates", [])
        analysis["statistical_method"].setdefault("standard_errors", "classical")
        analysis["statistical_method"].setdefault("transformations", [])
        analysis["statistical_method"].setdefault("exact_text", "")

        analysis["outcome"].setdefault("mapped_variable", "")
        analysis["outcome"].setdefault("file", "")
        analysis["outcome"].setdefault("rationale", "")
        analysis["outcome"].setdefault("exact_text", analysis["outcome"].get("plan_label", ""))
        analysis["outcome"].setdefault("plan_label", analysis["outcome"].get("exact_text", ""))

        analysis["treatment_variable"].setdefault("mapped_variable", "")
        analysis["treatment_variable"].setdefault("file", "")

    spec["planned_analyses"] = planned_analyses
    spec.setdefault("files_to_use", _fallback_files(data_files, planned_analyses[0]["outcome"], planned_analyses[0]["treatment_variable"]))
    spec.setdefault("decision_audit", [])
    return spec


def _first(value: Any, default: Any) -> Any:
    return value if value else default


def _available_files(workspace: Path) -> list[dict[str, Any]]:
    input_dir = workspace / "input"
    files = []
    for path in sorted(input_dir.rglob("*")):
        if path.is_file():
            files.append({
                "path": str(path.relative_to(input_dir)),
                "name": path.name,
                "suffix": path.suffix.lower(),
            })
    return files


def _fallback_primary_outcome(
    plan_contract: dict[str, Any],
    data_inventory: dict[str, Any],
    data_files: list[dict[str, Any]],
) -> dict[str, Any]:
    label = plan_contract.get("primary_outcome", {}).get("label", "Primary outcome")
    candidates = [
        col.get("name")
        for f in data_inventory.get("files", [])
        for col in f.get("columns", [])
        if any(role == "outcome" for role in col.get("role_candidates", []))
    ]
    # Prefer explicitly named outcomes over baseline covariates.
    # Baseline variables often contain "kwh" and get mislabeled as outcomes.
    def _priority(name: str) -> int:
        lower = name.lower()
        if any(k in lower for k in ["week1", "week8", "endline", "outcome", "result"]):
            return 0
        if "baseline" in lower:
            return 2
        return 1

    candidates.sort(key=_priority)
    mapped = candidates[0] if candidates else ""
    file_path = data_files[0]["path"] if data_files else ""
    return {
        "plan_label": label,
        "mapped_variable": mapped,
        "file": file_path,
        "sheet": "",
        "rationale": "Selected first outcome-like variable detected in data inventory.",
    }


def _fallback_treatment_variable(
    data_inventory: dict[str, Any],
    data_files: list[dict[str, Any]],
) -> dict[str, Any]:
    candidates = [
        col.get("name")
        for f in data_inventory.get("files", [])
        for col in f.get("columns", [])
        if any(role == "treatment" for role in col.get("role_candidates", []))
    ]
    mapped = candidates[0] if candidates else ""
    file_path = data_files[0]["path"] if data_files else ""
    return {
        "mapped_variable": mapped,
        "file": file_path,
    }


def _fallback_files(
    data_files: list[dict[str, Any]],
    primary_outcome: dict[str, Any],
    treatment_variable: dict[str, Any],
) -> list[str]:
    return [f["path"] for f in data_files]
