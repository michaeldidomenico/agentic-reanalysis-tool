"""Tests for plan_parser markdown extraction, fallback behavior, and multi-format support."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from reanalysis_tool.config import (
    Config,
    ExecutionConfig,
    InputConfig,
    LLMConfig,
    OutputConfig,
    ResearcherSimulationConfig,
    ValidationConfig,
)
from reanalysis_tool.plan_parser import (
    _PLAN_TEXT_EXTRACTORS,
    _SUPPORTED_PLAN_EXTENSIONS,
    _extract_json,
    _extract_text,
    _fallback_extraction,
    _structure_with_llm,
    parse_plan,
)


@pytest.fixture()
def config() -> Config:
    return Config(
        schema_version="1.0",
        project_name="test",
        input=InputConfig(
            analysis_plan_dir="examples/demo_project/input/analysis_plan",
            raw_data_dir="examples/demo_project/input/raw_data",
            metadata_dir="examples/demo_project/input/metadata",
        ),
        output=OutputConfig(ai_work_dir="/tmp/ai_work_test"),
        researcher_simulation=ResearcherSimulationConfig(),
        llm=LLMConfig(provider="openrouter", plan_model="mock-model", code_model="mock-model"),
        execution=ExecutionConfig(),
        validation=ValidationConfig(),
    )


class TestSupportedFormats:
    def test_supported_extensions_include_pdf_and_docx(self):
        assert ".pdf" in _SUPPORTED_PLAN_EXTENSIONS
        assert ".docx" in _SUPPORTED_PLAN_EXTENSIONS

    def test_extractors_registered_for_supported_formats(self):
        assert ".pdf" in _PLAN_TEXT_EXTRACTORS
        assert ".docx" in _PLAN_TEXT_EXTRACTORS

    def test_extract_text_dispatches_pdf(self):
        path = Path("examples/demo_project/input/analysis_plan/1808-energy-use-feedback.pdf")
        text = _extract_text(path)
        assert isinstance(text, str)
        assert len(text) > 1000
        assert "Analysis Plan" in text

    def test_extract_text_dispatches_docx(self):
        path = Path("examples/demo_project/input/analysis_plan/1808-energy-use-feedback.docx")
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


class TestExtractJson:
    def test_clean_json(self):
        assert _extract_json('{"a": 1}') == '{"a": 1}'

    def test_json_with_leading_and_trailing_whitespace(self):
        assert _extract_json('  \n{"a": 1}\n  ') == '{"a": 1}'

    def test_json_in_fenced_block_with_language_tag(self):
        raw = 'Here you go:\n```json\n{"a": 1}\n```'
        assert _extract_json(raw) == '{"a": 1}'

    def test_json_in_fenced_block_without_language_tag(self):
        raw = '```\n{"a": 1}\n```'
        assert _extract_json(raw) == '{"a": 1}'

    def test_trailing_text_after_closing_fence(self):
        raw = '{"a": 1}\n```\n\nHope this helps!'
        assert _extract_json(raw) == '{"a": 1}'

    def test_text_before_and_after_fenced_block(self):
        raw = 'Some intro\n```json\n{"a": 1}\n```\nOutro text'
        assert _extract_json(raw) == '{"a": 1}'

    def test_first_object_when_no_fences(self):
        raw = 'Sure thing: {"a": 1} and more text'
        assert _extract_json(raw) == '{"a": 1}'

    def test_nested_objects_with_fence(self):
        raw = '```json\n{"x": {"y": 1}}\n```'
        assert _extract_json(raw) == '{"x": {"y": 1}}'

    def test_plain_json_returns_unchanged(self):
        payload = '{"key": "value", "nested": {"a": 1}}'
        assert _extract_json(payload) == payload

    def test_no_json_falls_back_to_text(self):
        raw = "No JSON here, just prose."
        assert _extract_json(raw) == "No JSON here, just prose."


class TestFallbackExtraction:
    def test_fallback_returns_markdown(self):
        extraction, usage = _fallback_extraction("plan text", "/path/to/my_plan.pdf", "sha256:abc")
        assert "# Plan Extraction (fallback)" in extraction
        assert "plan text" in extraction
        assert usage["error"] == "LLM parsing failed or not attempted"


class TestStructureWithLlm:
    def _make_response(self, content: str, usage: dict | None = None):
        response = MagicMock()
        response.choices[0].message.content = content
        if usage is None:
            usage = {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30, "cost": 0.0}
        response.usage = usage
        return response

    def test_successful_markdown_extraction(self, config):
        client = MagicMock()
        client.chat.completions.create.return_value = self._make_response(
            '{"extraction_markdown": "# Plan Extraction\\n## Primary Outcome\\nTest outcome"}'
        )
        with patch("openai.OpenAI", return_value=client):
            extraction, usage = _structure_with_llm("plan text", config)
        assert "# Plan Extraction" in extraction
        assert "Test outcome" in extraction
        assert usage["total_tokens"] == 30

    def test_retry_on_first_malformed_response(self, config):
        client = MagicMock()
        client.chat.completions.create.side_effect = [
            self._make_response("This is not JSON."),
            self._make_response('{"extraction_markdown": "# Plan Extraction\\n## Primary Outcome\\nTest"}'),
        ]
        with patch("openai.OpenAI", return_value=client):
            extraction, usage = _structure_with_llm("plan text", config)
        assert "# Plan Extraction" in extraction
        assert client.chat.completions.create.call_count == 2
        assert usage["total_tokens"] == 30

    def test_raises_after_two_failures(self, config):
        client = MagicMock()
        client.chat.completions.create.return_value = self._make_response("not json")
        with patch("openai.OpenAI", return_value=client), pytest.raises(OSError):
            _structure_with_llm("plan text", config)

    def test_raises_when_api_key_missing(self, config):
        with patch.dict("os.environ", {}, clear=True), pytest.raises(
            OSError, match="OPENROUTER_API_KEY is not set"
        ):
            _structure_with_llm("plan text", config)


class TestParsePlan:
    def test_returns_fallback_when_llm_fails(self, tmp_path, config):
        docx_src = Path("examples/demo_project/input/analysis_plan/1808-energy-use-feedback.docx")
        docx_dst = tmp_path / "1808-energy-use-feedback.docx"
        docx_dst.write_bytes(docx_src.read_bytes())

        config.input.analysis_plan_dir = str(tmp_path)
        with patch("reanalysis_tool.plan_parser._structure_with_llm", side_effect=OSError("boom")):
            extraction, text, _usage = parse_plan(config)
        assert extraction.plan_id == "1808-energy-use-feedback"
        assert extraction.parse_status == "fallback"
        assert "# Plan Extraction (fallback)" in text
        assert extraction.source_file.endswith(".docx")

    def test_parses_docx_successfully(self, tmp_path, config):
        docx_src = Path("examples/demo_project/input/analysis_plan/1808-energy-use-feedback.docx")
        docx_dst = tmp_path / "1808-energy-use-feedback.docx"
        docx_dst.write_bytes(docx_src.read_bytes())

        config.input.analysis_plan_dir = str(tmp_path)

        fake_extraction = "# Plan Extraction\n## Primary Outcome\nTest outcome"
        fake_usage = {
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "total_tokens": 150,
            "cost": 0.0,
            "cost_currency": "USD",
            "model": "mock-model",
        }
        with patch("reanalysis_tool.plan_parser._structure_with_llm", return_value=(fake_extraction, fake_usage)):
            extraction, text, _usage = parse_plan(config)
        assert extraction.plan_id == "1808-energy-use-feedback"
        assert text == fake_extraction

    def test_raises_when_multiple_plan_files_present(self, tmp_path, config):
        pdf_src = Path("examples/demo_project/input/analysis_plan/1808-energy-use-feedback.pdf")
        docx_src = Path("examples/demo_project/input/analysis_plan/1808-energy-use-feedback.docx")
        (tmp_path / "1808-energy-use-feedback.pdf").write_bytes(pdf_src.read_bytes())
        (tmp_path / "1808-energy-use-feedback.docx").write_bytes(docx_src.read_bytes())

        config.input.analysis_plan_dir = str(tmp_path)
        with pytest.raises(ValueError, match="Multiple plan files found"):
            parse_plan(config)

    def test_raises_when_no_supported_plan_files(self, tmp_path, config):
        config.input.analysis_plan_dir = str(tmp_path)
        with pytest.raises(FileNotFoundError, match="No supported plan files found"):
            parse_plan(config)
