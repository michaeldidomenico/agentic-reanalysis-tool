"""Parse analysis plans from PDF/DOCX into a markdown extraction."""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

from docx import Document
from pydantic import BaseModel
from pypdf import PdfReader

from reanalysis_tool.config import Config


class PlanExtraction(BaseModel):
    schema_version: str = "1.0"
    plan_id: str
    source_file: str
    source_hash: str
    extraction: str  # markdown text
    parse_status: str = "success"  # or "fallback"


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
    """Pull a JSON object out of likely LLM return patterns."""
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


def _structure_with_llm(text: str, config: Config) -> tuple[str, dict[str, Any]]:
    from openai import OpenAI

    service = config.llm.service
    api_key = os.environ.get(service.api_key_env)
    if not api_key:
        raise OSError(
            f"{service.api_key_env} is not set. Set it to use LLM-assisted plan parsing."
        )

    client = OpenAI(
        base_url=service.base_url,
        api_key=api_key,
    )

    system = (
        "You are a research methods assistant. Extract a structured evidence contract "
        "from the provided analysis plan text. Return ONLY valid JSON with this shape: "
        '{"extraction_markdown":"string"}. '
        "The extraction_markdown should be a markdown document with sections for: "
        "Primary Outcome, Planned Analyses, Hard Constraints, Ambiguities, Study Design. "
        "Quote the plan's exact text wherever possible. "
    )
    user = f"PLAN TEXT:\n{text}\n\nJSON:"

    last_exc: Exception | None = None
    for attempt in range(2):
        try:
            response = client.chat.completions.create(
                model=config.llm.plan_model,
                temperature=0.0,
                max_tokens=config.llm.max_tokens,
                messages=[
                    {"role": "system", "content": system if attempt == 0 else "Return ONLY valid JSON. No commentary."},
                    {"role": "user", "content": user},
                ],
            )
            usage = _usage_from_response(response, config.llm.plan_model)
            content = response.choices[0].message.content or ""
            content = _extract_json(content)
            data = json.loads(content)
            extraction = data.get("extraction_markdown", "")
            if not extraction:
                extraction = content
            return extraction, usage
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt == 0:
                continue
            raise OSError("LLM plan parsing failed after retries.") from last_exc


def _fallback_extraction(text: str, source_file: str, source_hash: str) -> tuple[str, dict[str, Any]]:
    extraction = f"""# Plan Extraction (fallback)

## Source
- File: {source_file}
- Hash: {source_hash}

## Raw Plan Text
{text[:5000]}

## Note
LLM-assisted extraction failed. This is a raw text fallback.
Interpretations below are minimal.
"""
    usage = {"error": "LLM parsing failed or not attempted", "model": "none"}
    return extraction, usage


def parse_plan(config: Config, output_dir: Path | None = None) -> tuple[PlanExtraction, str, dict[str, Any]]:
    """Parse the analysis plan into a markdown extraction.

    Returns (PlanExtraction, markdown_text, usage_info).
    """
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
        extraction, usage = _structure_with_llm(text, config)
        parse_status = "success"
    except Exception:  # noqa: BLE001
        extraction, usage = _fallback_extraction(text, str(plan_path), source_hash)
        parse_status = "fallback"

    plan_extraction = PlanExtraction(
        plan_id=plan_path.stem,
        source_file=str(plan_path),
        source_hash=source_hash,
        extraction=extraction,
        parse_status=parse_status,
    )

    return plan_extraction, extraction, usage
