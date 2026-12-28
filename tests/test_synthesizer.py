"""Tests for synthesizer aggregation with outcome-based grouping and decision audit."""
from __future__ import annotations

import json
from pathlib import Path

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
from reanalysis_tool.synthesizer import synthesize


@pytest.fixture()
def config(tmp_path: Path) -> Config:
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
        llm=LLMConfig(provider="openrouter", plan_model="test-plan", code_model="test-code"),
        execution=ExecutionConfig(),
        validation=ValidationConfig(),
    )


def _write_run(tmp_path: Path, run_id: str, status: str, usage: dict | None = None):
    run_dir = tmp_path / "ai_work" / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "output").mkdir(parents=True, exist_ok=True)
    results = {
        "schema_version": "1.0",
        "run_id": run_id,
        "validation_status": status,
        "primary_results": [{"estimate": 1.0, "outcome": "week1_kwh", "decision_notes": ["complete case"]}] if status == "accepted" else [],
        "conclusion_classification": "null",
        "execution_time_seconds": 1.0,
        "llm_calls": 1,
        "llm_tokens": 150,
        "llm_cost": 0.0,
        "error": "" if status == "accepted" else "bad",
    }
    (run_dir / "output" / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    audit = {
        "schema_version": "1.0",
        "run_id": run_id,
        "archetype": "archetype_0",
        "model": "mock-model",
        "temperature": 0.7,
        "prompt_version": "v1.0",
        "plan_hash": "abc",
        "raw_data_manifest_hash": "",
        "files_accessed": [],
        "files_written": ["output/results.json"],
        "validation_status": status,
        "validation_warnings": [],
        "timestamp": "2026-10-23T00:00:00",
        "llm_usage": usage,
        "debug_retries": 0,
        "llm_calls": 1,
    }
    (run_dir / "output" / "audit_log.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")


class TestSynthesizerAggregation:
    def test_aggregates_runs(self, tmp_path: Path, config: Config):
        _write_run(tmp_path, "run_0001", "accepted", {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150, "cost": 0.01})
        _write_run(tmp_path, "run_0002", "accepted", {"prompt_tokens": 200, "completion_tokens": 80, "total_tokens": 280, "cost": 0.02})

        summary, _report = synthesize(config)
        assert summary["total_runs"] == 2
        assert summary["accepted_runs"] == 2
        assert summary["rejected_runs"] == 0
        assert summary["acceptance_rate"] == 1.0

    def test_groups_by_outcome(self, tmp_path: Path, config: Config):
        _write_run(tmp_path, "run_0001", "accepted")
        run2_dir = tmp_path / "ai_work" / "runs" / "run_0002"
        run2_dir.mkdir(parents=True)
        (run2_dir / "output").mkdir(parents=True)
        results2 = {
            "schema_version": "1.0",
            "run_id": "run_0002",
            "validation_status": "accepted",
            "primary_results": [{"estimate": 2.0, "outcome": "eight_week_kwh", "decision_notes": []}],
            "conclusion_classification": "null",
            "execution_time_seconds": 1.0,
            "llm_calls": 1,
            "llm_tokens": 150,
            "llm_cost": 0.0,
            "error": "",
        }
        (run2_dir / "output" / "results.json").write_text(json.dumps(results2, indent=2), encoding="utf-8")
        audit2 = {
            "schema_version": "1.0",
            "run_id": "run_0002",
            "archetype": "archetype_0",
            "model": "mock-model",
            "temperature": 0.7,
            "prompt_version": "v1.0",
            "plan_hash": "abc",
            "raw_data_manifest_hash": "",
            "files_accessed": [],
            "files_written": ["output/results.json"],
            "validation_status": "accepted",
            "validation_warnings": [],
            "timestamp": "2026-10-23T00:00:00",
            "llm_usage": None,
            "debug_retries": 0,
            "llm_calls": 1,
        }
        (run2_dir / "output" / "audit_log.json").write_text(json.dumps(audit2, indent=2), encoding="utf-8")

        summary, _report = synthesize(config)
        outcomes = summary["estimates_by_outcome"]
        # Labels are canonicalized post-hoc: "week1_kwh" -> "kwh|1 week", etc.
        assert "kwh|1 week" in outcomes
        assert "kwh|8 week" in outcomes
        assert outcomes["kwh|1 week"]["mean_estimate"] == 1.0
        assert outcomes["kwh|8 week"]["mean_estimate"] == 2.0

    def test_handles_failed_runs(self, tmp_path: Path, config: Config):
        _write_run(tmp_path, "run_0001", "accepted")
        _write_run(tmp_path, "run_0002", "failed_execution")

        summary, _report = synthesize(config)
        assert summary["accepted_runs"] == 1
        assert summary["rejected_runs"] == 1
        assert summary["acceptance_rate"] == 0.5

    def test_computes_cohens_d_when_missing(self, tmp_path: Path, config: Config):
        import pandas as pd
        
        # Create raw data
        raw_dir = tmp_path / "raw_data"
        raw_dir.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame({
            "treatment": [1, 1, 1, 0, 0, 0],
            "week1_kwh": [10, 12, 11, 5, 6, 7],
        })
        df.to_csv(raw_dir / "data.csv", index=False)
        
        # Create data inventory
        inventory = {
            "schema_version": "1.0",
            "inventory_id": "raw_data",
            "source_dirs": {"raw_data": str(raw_dir)},
            "files": [
                {
                    "path": "data.csv",
                    "format": "csv",
                    "n_rows": 6,
                    "n_columns": 2,
                    "columns": [
                        {"name": "treatment", "type": "integer", "missing_rate": 0.0, "unique_values": 2, "role_candidates": ["treatment"]},
                        {"name": "week1_kwh", "type": "integer", "missing_rate": 0.0, "unique_values": 6, "role_candidates": ["outcome"]},
                    ],
                    "sheets": [],
                    "duplicate_records": 0,
                    "warnings": [],
                }
            ],
            "derived_insights": {},
        }
        (tmp_path / "ai_work").mkdir(parents=True, exist_ok=True)
        (tmp_path / "ai_work" / "data_inventory.json").write_text(
            json.dumps(inventory, indent=2), encoding="utf-8"
        )
        
        # Write run without standardized_effect
        run_dir = tmp_path / "ai_work" / "runs" / "run_0001"
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "output").mkdir(parents=True, exist_ok=True)
        results = {
            "schema_version": "1.0",
            "run_id": "run_0001",
            "validation_status": "accepted",
            "primary_results": [{"estimate": 5.0, "outcome": "week1_kwh", "decision_notes": []}],
            "conclusion_classification": "null",
            "execution_time_seconds": 1.0,
            "llm_calls": 1,
            "llm_tokens": 150,
            "llm_cost": 0.0,
            "error": "",
        }
        (run_dir / "output" / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        audit = {
            "schema_version": "1.0",
            "run_id": "run_0001",
            "archetype": "archetype_0",
            "model": "mock-model",
            "temperature": 0.7,
            "prompt_version": "v1.0",
            "plan_hash": "abc",
            "raw_data_manifest_hash": "",
            "files_accessed": [],
            "files_written": ["output/results.json"],
            "validation_status": "accepted",
            "validation_warnings": [],
            "timestamp": "2026-10-23T00:00:00",
            "llm_usage": None,
            "debug_retries": 0,
            "llm_calls": 1,
        }
        (run_dir / "output" / "audit_log.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
        
        summary, _report = synthesize(config)
        outcome_summary = summary["estimates_by_outcome"]["kwh|1 week"]
        assert outcome_summary["mean_standardized_effect"] == pytest.approx(5.0)
        assert len(outcome_summary["standardized_effects"]) == 1
        assert outcome_summary["standardized_effects"][0] == pytest.approx(5.0)
