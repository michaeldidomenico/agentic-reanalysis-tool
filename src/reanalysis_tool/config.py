"""Configuration loading and validation."""
from __future__ import annotations

from pathlib import Path

import pydantic
import yaml

from reanalysis_tool.providers import Service, find_service


class InputConfig(pydantic.BaseModel):
    analysis_plan_dir: str
    raw_data_dir: str
    metadata_dir: str


class OutputConfig(pydantic.BaseModel):
    ai_work_dir: str
    run_isolation: bool = True


class LLMConfig(pydantic.BaseModel):
    provider: str
    # Needed only for a service that is not in providers.KNOWN_SERVICES.
    base_url: str | None = None
    api_key_env: str | None = None
    plan_model: str
    code_model: str
    debug_model: str | None = None
    conformance_model: str | None = None
    temperature: float = 0.7
    max_tokens: int = 4096
    code_max_tokens: int | None = None
    log_prompts: bool = True
    log_dir: str = "./ai_work/logs"

    @property
    def service(self) -> Service:
        """The model service that these settings describe."""
        return find_service(self.provider, self.base_url, self.api_key_env)

    @pydantic.model_validator(mode="after")
    def _refuse_unclear_service(self) -> LLMConfig:
        # Look the service up now, so that a mistake stops the tool before any run.
        self.service  # noqa: B018
        return self


class ExecutionConfig(pydantic.BaseModel):
    timeout_seconds: int = 30
    debug_retries: int = 2
    security_scan: bool = True


class ValidationConfig(pydantic.BaseModel):
    reject_plan_contradictions: bool = True
    reject_forbidden_file_access: bool = True
    reject_missing_primary_outcome_mapping: bool = True
    reject_empty_analytic_sample: bool = True
    reject_incompatible_model: bool = True


class ResearcherSimulationConfig(pydantic.BaseModel):
    mode: str = "archetype_stochastic"
    number_of_runs: int = 60
    archetype_sampling: dict = pydantic.Field(default_factory=lambda: {"mode": "equal_allocation"})
    force_diversity: bool = False
    blind_runs: bool = True


class Config(pydantic.BaseModel):
    schema_version: str
    project_name: str
    input: InputConfig
    output: OutputConfig
    researcher_simulation: ResearcherSimulationConfig
    llm: LLMConfig
    execution: ExecutionConfig
    validation: ValidationConfig = pydantic.Field(default_factory=ValidationConfig)

    model_config = {"extra": "forbid"}


def load_config(config_path: str | Path) -> Config:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    if not isinstance(raw, dict):
        raise TypeError("Config file must contain a YAML mapping.")

    config = Config.model_validate(raw)
    _resolve_paths(config, path.resolve().parent)
    return config


def _resolve_paths(config: Config, base: Path) -> None:
    config.input.analysis_plan_dir = str((base / config.input.analysis_plan_dir).resolve())
    config.input.raw_data_dir = str((base / config.input.raw_data_dir).resolve())
    config.input.metadata_dir = str((base / config.input.metadata_dir).resolve())
    config.output.ai_work_dir = str((base / config.output.ai_work_dir).resolve())
    config.llm.log_dir = str((base / config.llm.log_dir).resolve())
