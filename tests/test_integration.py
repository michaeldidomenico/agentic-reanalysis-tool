"""Integration test for the full agentic pipeline."""
from __future__ import annotations

from pathlib import Path

from reanalysis_tool.config import load_config
from reanalysis_tool.data_inventory import inspect_data
from reanalysis_tool.workspace import create_run_workspace

EXAMPLE = "examples/nycha_attempt2"


class TestIntegration:
    def test_example_project_config_loads(self):
        config = load_config(f"{EXAMPLE}/config.yaml")
        assert config.project_name == "nycha_attempt2"
        assert config.llm.plan_model == "qwen/qwen3.6-plus"
        assert config.llm.code_model == "deepseek/deepseek-v4.1-flash-1017"
        assert config.execution.debug_retries == 2

    def test_example_project_inventory(self):
        config = load_config(f"{EXAMPLE}/config.yaml")
        inventory = inspect_data(config)
        assert inventory.schema_version == "1.0"
        assert len(inventory.files) > 0

    def test_example_project_workspace_creation(self, tmp_path: Path):
        config = load_config(f"{EXAMPLE}/config.yaml")
        config.output.ai_work_dir = str(tmp_path / "ai_work")
        workspace = create_run_workspace(config, "run_0001")
        assert (workspace / "input").exists()
        assert (workspace / "work").exists()
        assert (workspace / "output").exists()
