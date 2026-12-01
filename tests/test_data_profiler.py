"""Tests for data_profiler deterministic profiling."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from reanalysis_tool.config import (
    Config,
    ExecutionConfig,
    InputConfig,
    LLMConfig,
    OutputConfig,
    ResearcherSimulationConfig,
)
from reanalysis_tool.data_inventory import inspect_data
from reanalysis_tool.data_profiler import profile_data


def _make_config(tmp_path: Path) -> Config:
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
        llm=LLMConfig(provider="openrouter", plan_model="test-model", code_model="test-model"),
        execution=ExecutionConfig(),
    )


class TestDataProfiler:
    def test_produces_markdown(self, tmp_path: Path):
        config = _make_config(tmp_path)
        raw_dir = tmp_path / "raw_data"
        raw_dir.mkdir(parents=True)
        df = pd.DataFrame({
            "treatment": [0, 1, 0, 1],
            "outcome": [1.0, 2.0, 1.5, 2.5],
            "covariate": [10, 20, 15, 25],
        })
        df.to_csv(raw_dir / "data.csv", index=False)

        inventory = inspect_data(config)
        profile = profile_data(config, inventory.model_dump())
        assert profile.startswith("# Data Profile")
        assert "Treatment/Control Balance" in profile

    def test_treatment_balance_counts(self, tmp_path: Path):
        config = _make_config(tmp_path)
        raw_dir = tmp_path / "raw_data"
        raw_dir.mkdir(parents=True)
        df = pd.DataFrame({
            "treatment": [0, 1, 0, 1, 0, 1],
            "outcome": [1.0, 2.0, 1.5, 2.5, 1.2, 2.1],
        })
        df.to_csv(raw_dir / "data.csv", index=False)

        inventory = inspect_data(config)
        profile = profile_data(config, inventory.model_dump())
        assert "Treatment n: 3" in profile
        assert "Control n: 3" in profile
