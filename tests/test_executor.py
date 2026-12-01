"""Tests for executor agent loop."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd

from reanalysis_tool.config import (
    Config,
    ExecutionConfig,
    InputConfig,
    LLMConfig,
    OutputConfig,
    ResearcherSimulationConfig,
)
from reanalysis_tool.executor import execute_run


def _make_config(tmp_path: Path, debug_retries: int = 1) -> Config:
    return Config(
        schema_version="1.0",
        project_name="test",
        input=InputConfig(
            analysis_plan_dir=str(tmp_path / "analysis_plan"),
            raw_data_dir=str(tmp_path / "raw_data"),
            metadata_dir=str(tmp_path / "metadata"),
        ),
        output=OutputConfig(ai_work_dir=str(tmp_path / "ai_work")),
        researcher_simulation=ResearcherSimulationConfig(),
        llm=LLMConfig(
            provider="openrouter",
            plan_model="test-plan",
            code_model="test-code",
            temperature=0.7,
        ),
        execution=ExecutionConfig(timeout_seconds=30, debug_retries=debug_retries, security_scan=True),
    )


def _make_response(content: str, usage: dict | None = None):
    response = MagicMock()
    response.choices[0].message.content = content
    if usage is None:
        usage = {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150, "cost": 0.0}
    response.usage = usage
    return response


class TestExecuteRun:
    def test_validation_failure_triggers_retry_when_debug_retries_ge_2(self, tmp_path: Path):
        """Validation failures should trigger a debug retry when debug_retries >= 2."""
        config = _make_config(tmp_path, debug_retries=2)
        workspace = tmp_path / "ai_work" / "runs" / "run_0001"
        workspace.mkdir(parents=True)
        (workspace / "input").mkdir()
        (workspace / "work").mkdir()
        (workspace / "output").mkdir()

        df = pd.DataFrame({
            "treatment": [0, 1, 0, 1],
            "outcome": [1.0, 2.0, 1.5, 2.5],
        })
        df.to_csv(workspace / "input" / "data.csv", index=False)

        plan_extraction = "# Plan Extraction\n## Primary Outcome\nOutcome: test"
        data_inventory = {
            "files": [{
                "path": "data.csv",
                "format": "csv",
                "columns": [
                    {"name": "treatment", "type": "integer", "missing_rate": 0.0, "unique_values": 2, "role_candidates": ["treatment"]},
                    {"name": "outcome", "type": "float", "missing_rate": 0.0, "unique_values": 4, "role_candidates": ["outcome"]},
                ],
            }]
        }

        bad_code = """
import pandas as pd
import json

df = pd.read_csv("input/data.csv")
results = [
    {
        "outcome": "wrong_column",
        "estimate": 0.5,
        "standard_error": 0.2,
        "p_value": 0.04,
        "n_analytic": 4,
        "confidence_interval": [0.01, 0.99],
        "model_summary": "OLS",
        "estimand": "intent_to_treat",
        "decision_notes": ["complete case"],
    }
]
print(json.dumps(results))
"""
        fixed_code = """
import pandas as pd
import json

df = pd.read_csv("input/data.csv")
results = [
    {
        "outcome": "outcome",
        "estimate": 0.5,
        "standard_error": 0.2,
        "p_value": 0.04,
        "n_analytic": 4,
        "confidence_interval": [0.01, 0.99],
        "model_summary": "OLS",
        "estimand": "intent_to_treat",
        "decision_notes": ["complete case"],
    }
]
print(json.dumps(results))
"""

        call_count = 0
        def mock_create(model, temperature, max_tokens, messages):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return _make_response(bad_code)
            return _make_response(fixed_code)

        with patch("reanalysis_tool.executor.OpenAI") as mock_client:
            mock_client.return_value.chat.completions.create.side_effect = mock_create
            results = execute_run(config, workspace, plan_extraction, data_inventory, "mixed_methods_evaluator")

        assert call_count == 2, f"Expected 2 LLM calls, got {call_count}"
        assert results["validation_status"] == "accepted"
        assert len(results["primary_results"]) == 1
        assert results["primary_results"][0]["outcome"] == "outcome"

    def test_validation_failure_no_retry_when_debug_retries_lt_2(self, tmp_path: Path):
        """Validation failures should NOT trigger a debug retry when debug_retries < 2."""
        config = _make_config(tmp_path, debug_retries=1)
        workspace = tmp_path / "ai_work" / "runs" / "run_0001"
        workspace.mkdir(parents=True)
        (workspace / "input").mkdir()
        (workspace / "work").mkdir()
        (workspace / "output").mkdir()

        df = pd.DataFrame({
            "treatment": [0, 1, 0, 1],
            "outcome": [1.0, 2.0, 1.5, 2.5],
        })
        df.to_csv(workspace / "input" / "data.csv", index=False)

        plan_extraction = "# Plan Extraction\n## Primary Outcome\nOutcome: test"
        data_inventory = {
            "files": [{
                "path": "data.csv",
                "format": "csv",
                "columns": [
                    {"name": "treatment", "type": "integer", "missing_rate": 0.0, "unique_values": 2, "role_candidates": ["treatment"]},
                    {"name": "outcome", "type": "float", "missing_rate": 0.0, "unique_values": 4, "role_candidates": ["outcome"]},
                ],
            }]
        }

        bad_code = """
import pandas as pd
import json

df = pd.read_csv("input/data.csv")
results = [
    {
        "outcome": "wrong_column",
        "estimate": 0.5,
        "standard_error": 0.2,
        "p_value": 0.04,
        "n_analytic": 4,
        "confidence_interval": [0.01, 0.99],
        "model_summary": "OLS",
        "estimand": "intent_to_treat",
        "decision_notes": ["complete case"],
    }
]
print(json.dumps(results))
"""

        with patch("reanalysis_tool.executor.OpenAI") as mock_client:
            mock_client.return_value.chat.completions.create.return_value = _make_response(bad_code)
            results = execute_run(config, workspace, plan_extraction, data_inventory, "mixed_methods_evaluator")

        assert results["validation_status"] == "failed_execution"
        assert "Invalid outcome column" in results["error"]

    def test_successful_run(self, tmp_path: Path):
        config = _make_config(tmp_path)
        workspace = tmp_path / "ai_work" / "runs" / "run_0001"
        workspace.mkdir(parents=True)
        (workspace / "input").mkdir()
        (workspace / "work").mkdir()
        (workspace / "output").mkdir()

        # Create a fake data file
        df = pd.DataFrame({
            "treatment": [0, 1, 0, 1],
            "outcome": [1.0, 2.0, 1.5, 2.5],
        })
        df.to_csv(workspace / "input" / "data.csv", index=False)

        plan_extraction = "# Plan Extraction\n## Primary Outcome\nOutcome: test"
        data_inventory = {
            "files": [{
                "path": "data.csv",
                "format": "csv",
                "columns": [
                    {"name": "treatment", "type": "integer", "missing_rate": 0.0, "unique_values": 2, "role_candidates": ["treatment"]},
                    {"name": "outcome", "type": "float", "missing_rate": 0.0, "unique_values": 4, "role_candidates": ["outcome"]},
                ],
            }]
        }

        code_str = """
import pandas as pd
import json

df = pd.read_csv("input/data.csv")
results = [
    {
        "outcome": "outcome",
        "estimate": 0.5,
        "standard_error": 0.2,
        "p_value": 0.04,
        "n_analytic": 4,
        "confidence_interval": [0.01, 0.99],
        "model_summary": "OLS",
        "estimand": "intent_to_treat",
        "decision_notes": ["complete case"],
    }
]
print(json.dumps(results))
"""

        with patch("reanalysis_tool.executor.OpenAI") as mock_client:
            mock_client.return_value.chat.completions.create.return_value = _make_response(code_str)
            results = execute_run(config, workspace, plan_extraction, data_inventory, "mixed_methods_evaluator")

        assert results["validation_status"] == "accepted"
        assert len(results["primary_results"]) == 1
        assert results["primary_results"][0]["estimate"] == 0.5
