"""Tests for plan_parser text extraction and multi-format support."""
from __future__ import annotations

from pathlib import Path

import pytest

from reanalysis_tool.plan_parser import (
    _PLAN_TEXT_EXTRACTORS,
    _extract_text,
)


class TestSupportedFormats:
    def test_extractors_registered_for_supported_formats(self):
        assert ".pdf" in _PLAN_TEXT_EXTRACTORS
        assert ".docx" in _PLAN_TEXT_EXTRACTORS

    def test_extract_text_dispatches_pdf(self):
        path = Path("examples/nycha_attempt1/analysis_plan/1808-energy-use-feedback.pdf")
        text = _extract_text(path)
        assert isinstance(text, str)
        assert len(text) > 1000
        assert "Analysis Plan" in text

    def test_extract_text_dispatches_docx(self):
        path = Path("examples/nycha_attempt1/analysis_plan/1808-energy-use-feedback.docx")
        text = _extract_text(path)
        assert isinstance(text, str)
        assert len(text) > 1000
        assert "Analysis Plan" in text

    def test_extract_text_rejects_unsupported_format(self):
        with pytest.raises(ValueError, match="Unsupported plan format"):
            _extract_text(Path("plan.txt"))

    def test_extract_text_error_lists_supported_formats(self):
        with pytest.raises(ValueError, match=r"Supported:.*\.pdf.*\.docx|Supported:.*\.docx.*\.pdf"):
            _extract_text(Path("plan.txt"))
