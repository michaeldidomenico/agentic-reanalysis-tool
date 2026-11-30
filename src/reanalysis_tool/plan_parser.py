"""Parse analysis plans from PDF/DOCX into a structured plan contract and evidence."""
from __future__ import annotations

import hashlib
import yaml
import json
import os
import re
from pathlib import Path
from typing import Any

from docx import Document
from pydantic import BaseModel, ValidationError
from pypdf import PdfReader

from reanalysis_tool.config import Config


class PlannedAnalysis(BaseModel):
    id: str
    name: str
    section: str = ""
    source_text: str = ""
    is_primary: bool = True
    outcome: dict[str, str] = {}
    estimand: str = ""
    hypothesis_test: str = ""
    exclusion_criteria: list[str] = []
    statistical_method: str = ""
    other_notes: list[str] = []
    assumptions: list[str] = []


class PlanEvidence(BaseModel):
    schema_version: str = "1.0"
    plan_id: str
    source_file: str
    source_hash: str
    planned_analyses: list[dict[str, Any]] = []
    unbundled_elements: list[dict[str, Any]] = []


class PlanContract(BaseModel):
    schema_version: str = "1.0"
    plan_id: str
    source_file: str
    source_hash: str
    planned_analyses: list[dict[str, Any]] = []
    unbundled_elements: list[dict[str, Any]] = []


_SUPPORTED_PLAN_EXTENSIONS = {".pdf", ".docx"}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return f"sha256:{h.hexdigest()}"


def _extract_text_from_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    pages = []
    for page in reader.pages:
        txt = page.extract_text() or ""
        pages.append(txt)
    return "\n".join(pages)


def _extract_text_from_docx(path: Path) -> str:
    doc = Document(str(path))
    lines = []
    for para in doc.paragraphs:
        txt = para.text.strip()
        if txt:
            lines.append(txt)
    return "\n".join(lines)


_PLAN_TEXT_EXTRACTORS: dict[str, Any] = {
    ".pdf": _extract_text_from_pdf,
    ".docx": _extract_text_from_docx,
}


def _extract_text(path: Path) -> str:
    ext = path.suffix.lower()
    extractor = _PLAN_TEXT_EXTRACTORS.get(ext)
    if extractor is None:
        raise ValueError(
            f"Unsupported plan format: {ext}. Supported: {sorted(_PLAN_TEXT_EXTRACTORS)}"
        )
    return extractor(path)


def _extract_json(text: str) -> str:
    """Pull a JSON object out of likely LLM return patterns.

    Order of preference:
    1. First ```json ... ``` or ``` ... ``` fenced block.
    2. First top-level {...} object in the text.
    3. The stripped raw text as a last resort.
    """
    text = text.strip()
    match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', text)
    if match:
        return match.group(1).strip()
    match = re.search(r'\{[\s\S]*\}', text)
    if match:
        return match.group(0).strip()
    return text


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


def _structure_with_llm(text: str, config: Config) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any]]:
    from openai import OpenAI

    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise OSError(
            "OPENROUTER_API_KEY is not set. Set it to use LLM-assisted plan parsing."
        )

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )

    system = (
        "You are a research methods assistant. Extract a structured evidence contract "
        "from the provided analysis plan text. Return ONLY valid JSON with this shape: "
        '{"plan_id":"string","planned_analyses":[{"id":"string","name":"string","section":"string",'
        '"source_text":"string","is_primary":true,"outcome":{"exact_text":"string","plan_label":"string",'
        '"rationale":"string"},"estimand":"string","hypothesis_test":"string",'
        '"exclusion_criteria":["string"],"statistical_method":"string","other_notes":["string"],'
        '"assumptions":["string"]}],'
        '"unbundled_elements":[{"category":"string","exact_text":"string","is_binding":true}]}. '
        "Capture every named analysis, test, outcome, exclusion, and constraint from the plan. "
        "Use exact plan language in source_text and exact_text fields. Do not invent details."
    )
    user = f"PLAN TEXT:\n{text}\n\nJSON:"

    for attempt in range(2):
        try:
            response = client.chat.completions.create(
                model=config.llm.model,
                temperature=0.0,
                max_tokens=config.llm.max_tokens,
                messages=[
                    {"role": "system", "content": system if attempt == 0 else "Return ONLY valid JSON. No commentary."},
                    {"role": "user", "content": user},
                ],
            )
            usage = _usage_from_response(response, config.llm.model)
            content = response.choices[0].message.content or ""
            content = _extract_json(content)
            data = json.loads(content)
            contract = _derive_contract(data)
            return data, usage, contract
        except Exception:
            if attempt == 0:
                continue
            raise
    raise OSError("LLM plan parsing failed after retries.")


def _derive_contract(evidence: dict[str, Any]) -> dict[str, Any]:
    return {
        "plan_id": evidence.get("plan_id", ""),
        "source_file": evidence.get("source_file", ""),
        "source_hash": evidence.get("source_hash", ""),
        "planned_analyses": evidence.get("planned_analyses", []),
        "unbundled_elements": evidence.get("unbundled_elements", []),
    }


def _fallback_evidence(text: str, source_file: str, source_hash: str) -> dict[str, Any]:
    return {
        "plan_id": Path(source_file).stem,
        "source_file": source_file,
        "source_hash": source_hash,
        "planned_analyses": [
            {
                "id": "analysis-fallback",
                "name": "Fallback analysis",
                "section": "",
                "source_text": "",
                "is_primary": True,
                "outcome": {"exact_text": "", "plan_label": "", "rationale": "LLM parsing failed"},
                "estimand": "unspecified",
                "hypothesis_test": "",
                "exclusion_criteria": [],
                "statistical_method": "",
                "other_notes": ["Full plan parsing requires LLM configuration"],
                "assumptions": [],
            }
        ],
        "unbundled_elements": [],
    }


def _fallback_contract(evidence: dict[str, Any]) -> dict[str, Any]:
    return _derive_contract(evidence)


def parse_plan(config: Config, output_dir: Path | None = None) -> tuple[PlanEvidence, PlanContract]:
    plan_dir = Path(config.input.analysis_plan_dir)
    if not plan_dir.exists() or not plan_dir.is_dir():
        raise FileNotFoundError(f"Analysis plan directory not found: {plan_dir}")

    files = [
        p
        for p in plan_dir.iterdir()
        if p.suffix.lower() in _SUPPORTED_PLAN_EXTENSIONS and p.is_file()
    ]
    if not files:
        supported = ", ".join(sorted(_SUPPORTED_PLAN_EXTENSIONS))
        raise FileNotFoundError(
            f"No supported plan files found in analysis_plan_dir. Supported: {supported}"
        )
    if len(files) > 1:
        raise ValueError(f"Multiple plan files found: {files}. Expected exactly one.")

    plan_path = files[0]
    text = _extract_text(plan_path)
    source_hash = _sha256(plan_path)

    try:
        evidence_data, usage, contract_data = _structure_with_llm(text, config)
    except Exception:  # noqa: BLE001
        evidence_data = _fallback_evidence(text, str(plan_path), source_hash)
        contract_data = _fallback_contract(evidence_data)
        usage = None

    out_dir = output_dir if output_dir is not None else Path(config.output.ai_work_dir)
    usage_path = out_dir / "plan_parse_usage.json"
    usage_path.parent.mkdir(parents=True, exist_ok=True)
    usage_path.write_text(
        json.dumps(usage or {"error": "LLM parsing failed or not attempted"}, indent=2),
        encoding="utf-8",
    )

    evidence_data["plan_id"] = plan_path.stem
    evidence_data["source_file"] = str(plan_path)
    evidence_data["source_hash"] = source_hash
    contract_data["plan_id"] = plan_path.stem
    contract_data["source_file"] = str(plan_path)
    contract_data["source_hash"] = source_hash

    try:
        plan_evidence = PlanEvidence.model_validate(evidence_data)
    except ValidationError:
        evidence_data = _fallback_evidence(text, str(plan_path), source_hash)
        plan_evidence = PlanEvidence.model_validate(evidence_data)

    try:
        plan_contract = PlanContract.model_validate(contract_data)
    except ValidationError:
        contract_data = _fallback_contract(evidence_data)
        plan_contract = PlanContract.model_validate(contract_data)

    # Write outputs after validation
    evidence_path = out_dir / "plan_evidence.yaml"
    evidence_path.write_text(
        yaml.dump(plan_evidence.model_dump(mode="json"), default_flow_style=False, sort_keys=False),
        encoding="utf-8",
    )
    contract_path = out_dir / "plan_contract.json"
    contract_path.write_text(plan_contract.model_dump_json(indent=2), encoding="utf-8")

    return plan_evidence, plan_contract
