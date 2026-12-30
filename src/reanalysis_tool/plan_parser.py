"""Parse analysis plans from PDF/DOCX into markdown text."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from docx import Document
from pypdf import PdfReader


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


_PLAN_TEXT_EXTRACTORS: dict[str, Callable[[Path], str]] = {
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
