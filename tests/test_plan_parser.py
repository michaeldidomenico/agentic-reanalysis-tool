"""Tests for plan_parser JSON extraction, fallback behavior, and multi-format support."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import yaml

from reanalysis_tool.config import (
    Config,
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
    _fallback_evidence,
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
        llm=LLMConfig(provider="openrouter", model="mock-model"),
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


class TestFallbackEvidence:
    def test_uses_pdf_stem_as_plan_id(self):
        result = _fallback_evidence("text", "/path/to/my_plan.pdf", "sha256:abc")
        assert result["plan_id"] == "my_plan"

    def test_uses_docx_stem_as_plan_id(self):
        result = _fallback_evidence("text", "/path/to/my_plan.docx", "sha256:abc")
        assert result["plan_id"] == "my_plan"

    def test_has_expected_defaults(self):
        result = _fallback_evidence("some text", "test.pdf", "sha256:123")
        assert result["planned_analyses"][0]["id"] == "analysis-fallback"
        assert result["planned_analyses"][0]["estimand"] == "unspecified"
        assert result["unbundled_elements"] == []

    def test_fallback_analysis_has_other_notes(self):
        result = _fallback_evidence("some text", "test.pdf", "sha256:123")
        assert "Full plan parsing requires LLM configuration" in result["planned_analyses"][0]["other_notes"]

    def test_fallback_outcome_has_no_mapped_variable(self):
        result = _fallback_evidence("some text", "test.pdf", "sha256:123")
        assert "mapped_variable" not in result["planned_analyses"][0]["outcome"]


class TestStructureWithLlm:
    def _make_response(self, content: str, usage: dict | None = None):
        response = MagicMock()
        response.choices[0].message.content = content
        if usage is None:
            usage = {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30, "cost": 0.0}
        response.usage = usage
        return response

    def test_successful_json_extraction(self, config):
        client = MagicMock()
        client.chat.completions.create.return_value = self._make_response(
            '{"plan_id": "p1", "planned_analyses": [{"id": "a1", "name": "Primary", "section": "", "source_text": "", "is_primary": true, "outcome": {"exact_text": "x", "plan_label": "y", "rationale": "z"}, "estimand": "intent_to_treat", "hypothesis_test": "two-sided", "exclusion_criteria": [], "statistical_method": "linear regression", "other_notes": [], "assumptions": []}], "unbundled_elements": []}'
        )
        with patch("openai.OpenAI", return_value=client):
            result, usage, contract = _structure_with_llm("plan text", config)
        assert result["plan_id"] == "p1"
        assert result["planned_analyses"][0]["id"] == "a1"
        assert "mapped_variable" not in result["planned_analyses"][0]["outcome"]
        assert usage["total_tokens"] == 30
        assert contract["planned_analyses"][0]["id"] == "a1"

    def test_trailing_text_after_fence(self, config):
        client = MagicMock()
        client.chat.completions.create.return_value = self._make_response(
            '{"plan_id": "p1", "planned_analyses": [{"id": "a1", "name": "Primary", "section": "", "source_text": "", "is_primary": true, "outcome": {"exact_text": "x", "plan_label": "y", "rationale": "z"}, "estimand": "intent_to_treat", "hypothesis_test": "two-sided", "exclusion_criteria": [], "statistical_method": "linear regression", "other_notes": [], "assumptions": []}], "unbundled_elements": []}\n```\n\nLet me know if you need anything else.'
        )
        with patch("openai.OpenAI", return_value=client):
            result, usage, contract = _structure_with_llm("plan text", config)
        assert result["plan_id"] == "p1"
        assert result["planned_analyses"][0]["id"] == "a1"
        assert "mapped_variable" not in result["planned_analyses"][0]["outcome"]
        assert usage["total_tokens"] == 30

    def test_retry_on_first_malformed_response(self, config):
        client = MagicMock()
        client.chat.completions.create.side_effect = [
            self._make_response("This is not JSON."),
            self._make_response('{"plan_id": "p1", "planned_analyses": [{"id": "a1", "name": "Primary", "section": "", "source_text": "", "is_primary": true, "outcome": {"exact_text": "x", "plan_label": "y", "rationale": "z"}, "estimand": "intent_to_treat", "hypothesis_test": "two-sided", "exclusion_criteria": [], "statistical_method": "linear regression", "other_notes": [], "assumptions": []}], "unbundled_elements": []}'),
        ]
        with patch("openai.OpenAI", return_value=client):
            result, usage, contract = _structure_with_llm("plan text", config)
        assert result["plan_id"] == "p1"
        assert client.chat.completions.create.call_count == 2
        assert usage["total_tokens"] == 30

    def test_raises_after_two_failures(self, config):
        client = MagicMock()
        client.chat.completions.create.return_value = self._make_response("not json")
        with patch("openai.OpenAI", return_value=client), pytest.raises(Exception):  # noqa: B017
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
            evidence, contract = parse_plan(config)
        assert evidence.plan_id == "1808-energy-use-feedback"
        assert contract.plan_id == "1808-energy-use-feedback"
        assert evidence.planned_analyses[0]["estimand"] == "unspecified"
        assert evidence.source_file.endswith("1808-energy-use-feedback.docx")

    def test_validates_malformed_llm_output_to_fallback(self, tmp_path, config):
        docx_src = Path("examples/demo_project/input/analysis_plan/1808-energy-use-feedback.docx")
        docx_dst = tmp_path / "1808-energy-use-feedback.docx"
        docx_dst.write_bytes(docx_src.read_bytes())

        config.input.analysis_plan_dir = str(tmp_path)
        bad_data = {"plan_id": "p1", "planned_analyses": [], "unbundled_elements": []}
        with patch("reanalysis_tool.plan_parser._structure_with_llm", return_value=(bad_data, {"total_tokens": 5}, bad_data)):
            evidence, contract = parse_plan(config)
        # Empty planned_analyses is now structurally valid; system accepts LLM output as-is
        assert evidence.plan_id == "p1"
        assert contract.plan_id == "p1"
        assert evidence.planned_analyses == []

    def test_parses_docx_without_fallback(self, tmp_path, config):
        docx_src = Path("examples/demo_project/input/analysis_plan/1808-energy-use-feedback.docx")
        docx_dst = tmp_path / "1808-energy-use-feedback.docx"
        docx_dst.write_bytes(docx_src.read_bytes())

        config.input.analysis_plan_dir = str(tmp_path)

        fake_data = {
            "plan_id": "1808",
            "planned_analyses": [
                {
                    "id": "a1",
                    "name": "Primary one-week",
                    "section": "Primary",
                    "source_text": "exact text",
                    "is_primary": True,
                    "outcome": {"exact_text": "one-week outcome", "plan_label": "Primary one-week", "rationale": "matched"},
                    "estimand": "intent_to_treat",
                    "hypothesis_test": "two-sided",
                    "exclusion_criteria": [],
                    "statistical_method": "linear regression",
                    "other_notes": [],
                    "assumptions": [],
                }
            ],
            "unbundled_elements": [],
        }
        fake_contract = {"plan_id": "1808", "planned_analyses": fake_data["planned_analyses"], "unbundled_elements": []}
        fake_usage = {
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "total_tokens": 150,
            "cost": 0.0,
            "cost_currency": "USD",
            "model": "mock-model",
        }
        with patch("reanalysis_tool.plan_parser._structure_with_llm", return_value=(fake_data, fake_usage, fake_contract)):
            evidence, contract = parse_plan(config)
        assert evidence.plan_id == "1808"
        assert contract.plan_id == "1808"
        assert evidence.planned_analyses[0]["id"] == "a1"
        assert contract.planned_analyses[0]["id"] == "a1"
        assert "mapped_variable" not in evidence.planned_analyses[0]["outcome"]
        assert evidence.source_file.endswith(".docx")

        usage_path = tmp_path / "plan_parse_usage.json"
        if not usage_path.exists():
            usage_path = Path(config.output.ai_work_dir) / "plan_parse_usage.json"
        usage = json.loads(usage_path.read_text(encoding="utf-8"))
        assert usage["total_tokens"] == 150
        assert usage["prompt_tokens"] == 100

    def test_parses_pdf_without_fallback(self, tmp_path, config):
        pdf_src = Path("examples/demo_project/input/analysis_plan/1808-energy-use-feedback.pdf")
        pdf_dst = tmp_path / "1808-energy-use-feedback.pdf"
        pdf_dst.write_bytes(pdf_src.read_bytes())

        config.input.analysis_plan_dir = str(tmp_path)

        fake_data = {
            "plan_id": "1808",
            "planned_analyses": [
                {
                    "id": "a1",
                    "name": "Primary one-week",
                    "section": "Primary",
                    "source_text": "exact text",
                    "is_primary": True,
                    "outcome": {"exact_text": "one-week outcome", "plan_label": "Primary one-week", "rationale": "matched"},
                    "estimand": "intent_to_treat",
                    "hypothesis_test": "two-sided",
                    "exclusion_criteria": [],
                    "statistical_method": "linear regression",
                    "other_notes": [],
                    "assumptions": [],
                }
            ],
            "unbundled_elements": [],
        }
        fake_contract = {"plan_id": "1808", "planned_analyses": fake_data["planned_analyses"], "unbundled_elements": []}
        fake_usage = {
            "prompt_tokens": 200,
            "completion_tokens": 80,
            "total_tokens": 280,
            "cost": 0.0,
            "cost_currency": "USD",
            "model": "mock-model",
        }
        with patch("reanalysis_tool.plan_parser._structure_with_llm", return_value=(fake_data, fake_usage, fake_contract)):
            evidence, contract = parse_plan(config)
        assert evidence.plan_id == "1808"
        assert contract.plan_id == "1808"
        assert evidence.planned_analyses[0]["id"] == "a1"
        assert "mapped_variable" not in evidence.planned_analyses[0]["outcome"]
        assert evidence.source_file.endswith(".pdf")

        usage_path = Path(config.output.ai_work_dir) / "plan_parse_usage.json"
        usage = json.loads(usage_path.read_text(encoding="utf-8"))
        assert usage["total_tokens"] == 280
        assert usage["prompt_tokens"] == 200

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
