"""Tests that people choose their model service in config.yaml.

The tool itself calls a model in three places: the plan check, the summary of the
plan, and the plan parser.  Each call must go to the service named by
``llm.provider`` and must use that service's own key.  Mike's projects say
``provider: "openrouter"``, so the OpenRouter cases below also check that nothing
changes for them.

The tests replace only the step that sends a request.  The real OpenAI client is
still built, so we can read the address and the key it would have used.  No test
uses the network.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from click.testing import CliRunner
from openai.resources.chat.completions import Completions

from reanalysis_tool.cli import main
from reanalysis_tool.config import load_config
from reanalysis_tool.opencode_runner import run_opencode
from reanalysis_tool.plan_parser import _structure_with_llm
from reanalysis_tool.spec_generator import extract_analysis_spec

OPENROUTER = ("https://openrouter.ai/api/v1", "openrouter-key")
LUMEN = ("https://lumen.computes.illinois.edu/v1", "lumen-key")
CAMPUS = ("https://models.example.edu/v1", "campus-key")

# The tool knows only OpenRouter by name.  Any other service needs an address and the
# name of its key.  Lumen, at the University of Illinois, is the README's example.
CAMPUS_SETTINGS = {"base_url": CAMPUS[0], "api_key_env": "CAMPUS_KEY"}
LUMEN_SETTINGS = {"base_url": LUMEN[0], "api_key_env": "LUMEN_API_KEY"}

# What a person writes under ``llm:`` in config.yaml, and the (address, key) that
# each request must then use.
SERVICES = [
    pytest.param({"provider": "openrouter"}, OPENROUTER, id="openrouter"),
    pytest.param({"provider": "lumen", **LUMEN_SETTINGS}, LUMEN, id="lumen"),
    pytest.param({"provider": "campus", **CAMPUS_SETTINGS}, CAMPUS, id="campus"),
]

# One reply that all three callers can read, because each ignores the others' fields.
MODEL_REPLY = json.dumps({
    "conforms": True, "violations": [], "reasoning": "ok",
    "extraction_markdown": "# Plan",
    "primary_outcome": "y",
    "estimands": [{"outcome_column": "y", "model_family": "OLS"}],
})

RESULTS = [{
    "outcome": "y", "estimate": -0.5, "standard_error": 0.1, "p_value": 0.01,
    "n_analytic": 100, "confidence_interval": [-0.7, -0.3],
    "model_summary": "OLS", "estimand": "ATE", "decision_notes": [],
}]


@pytest.fixture
def requests_sent(monkeypatch):
    """Record the (address, key) of each request instead of sending it."""
    sent = []

    def fake_create(self, **kwargs):
        sent.append((str(self._client.base_url).rstrip("/"), self._client.api_key))
        return SimpleNamespace(
            choices=[SimpleNamespace(
                finish_reason="stop", message=SimpleNamespace(content=MODEL_REPLY),
            )],
            usage={},
        )

    monkeypatch.setattr(Completions, "create", fake_create)
    return sent


@pytest.fixture
def all_keys(monkeypatch):
    """Set every key, so that a test fails if one service is sent another's key."""
    monkeypatch.setenv("OPENROUTER_API_KEY", OPENROUTER[1])
    monkeypatch.setenv("LUMEN_API_KEY", LUMEN[1])
    monkeypatch.setenv("CAMPUS_KEY", CAMPUS[1])


def make_config(tmp_path: Path, **llm_settings):
    """Make a project with ``reanalysis init``, then edit config.yaml as a person would."""
    project = tmp_path / "project"
    outcome = CliRunner().invoke(main, ["init", "--path", str(project)])
    assert outcome.exit_code == 0, outcome.output
    config_path = project / "config.yaml"
    settings = yaml.safe_load(config_path.read_text())
    settings["llm"].update(llm_settings)
    config_path.write_text(yaml.safe_dump(settings))
    return load_config(config_path)


def run_plan_check(tmp_path: Path, config) -> dict:
    """Finish one run whose results already exist, which triggers the plan check."""
    workspace = tmp_path / "run_0001"
    (workspace / "output").mkdir(parents=True)
    (workspace / "output" / "results.json").write_text(json.dumps(RESULTS))
    (workspace / "output" / "generated_code.py").write_text("print(1)\n")
    (workspace / "plan_text.md").write_text("# Plan\n")
    # `true` exits at once, so it stands in for the OpenCode agent.
    result = run_opencode(
        workspace, None, opencode_bin="true", timeout=10,
        settle_stable_for=0.05, config=config,
    )
    return result["plan_conformance"]


# ---------------------------------------------------------------------------
# Each of the three model calls goes to the chosen service, with its own key
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(("settings", "expected"), SERVICES)
def test_plan_check_uses_chosen_service(
    tmp_path, requests_sent, all_keys, settings, expected,
):
    audit = run_plan_check(tmp_path, make_config(tmp_path, **settings))
    assert requests_sent == [expected]
    assert audit["skipped"] is False


@pytest.mark.parametrize(("settings", "expected"), SERVICES)
def test_plan_summary_uses_chosen_service(
    tmp_path, requests_sent, all_keys, settings, expected,
):
    config = make_config(tmp_path, **settings)
    extract_analysis_spec(config, "# Plan", {"n_files": 0, "files": []})
    assert requests_sent == [expected]


@pytest.mark.parametrize(("settings", "expected"), SERVICES)
def test_plan_parser_uses_chosen_service(
    tmp_path, requests_sent, all_keys, settings, expected,
):
    _structure_with_llm("plan text", make_config(tmp_path, **settings))
    assert requests_sent == [expected]


# ---------------------------------------------------------------------------
# The default service, and missing keys
# ---------------------------------------------------------------------------

def test_new_project_uses_openrouter(tmp_path, requests_sent, all_keys):
    """A person who never edits the provider gets OpenRouter, as before."""
    run_plan_check(tmp_path, make_config(tmp_path))
    assert requests_sent == [OPENROUTER]


def test_missing_lumen_key_is_named_and_nothing_is_sent(
    tmp_path, requests_sent, monkeypatch,
):
    """An OpenRouter key must not stand in for a missing Lumen key.

    The check is skipped, as it is now for a missing OpenRouter key, and the saved
    reason names the key that the person has to set.
    """
    monkeypatch.setenv("OPENROUTER_API_KEY", OPENROUTER[1])
    monkeypatch.delenv("LUMEN_API_KEY", raising=False)
    audit = run_plan_check(
        tmp_path, make_config(tmp_path, provider="lumen", **LUMEN_SETTINGS))
    assert requests_sent == []
    assert audit["skipped"] is True
    assert "LUMEN_API_KEY" in audit["reasoning"]


def test_summary_and_parser_stop_without_lumen_key(
    tmp_path, requests_sent, monkeypatch,
):
    """The plan summary and the plan parser must not borrow another service's key.

    Both raise an error that names the missing key, as they do now for OpenRouter.
    The OpenAI client reads OPENAI_API_KEY by itself when it is given no key, so
    that key is set here too.
    """
    monkeypatch.setenv("OPENROUTER_API_KEY", OPENROUTER[1])
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    monkeypatch.delenv("LUMEN_API_KEY", raising=False)
    config = make_config(tmp_path, provider="lumen", **LUMEN_SETTINGS)
    with pytest.raises(OSError, match="LUMEN_API_KEY"):
        extract_analysis_spec(config, "# Plan", {"n_files": 0, "files": []})
    with pytest.raises(OSError, match="LUMEN_API_KEY"):
        _structure_with_llm("plan text", config)
    assert requests_sent == []


# ---------------------------------------------------------------------------
# Mistakes in config.yaml stop the tool when it loads the file
# ---------------------------------------------------------------------------

def test_unknown_service_is_refused(tmp_path):
    """The error for a misspelled name lists the names the tool knows."""
    with pytest.raises(ValueError) as error:
        make_config(tmp_path, provider="lumne")
    for name in ("lumne", "openrouter"):
        assert name in str(error.value)


def test_no_other_service_is_built_in(tmp_path):
    """The tool names no university's or company's service besides OpenRouter.

    A person at Illinois writes Lumen's address in config.yaml, as a person anywhere
    else writes the address of the service they use.
    """
    with pytest.raises(ValueError, match="base_url"):
        make_config(tmp_path, provider="lumen")


def test_address_without_key_name_is_refused(tmp_path):
    """Otherwise the tool could send a known service's key to the new address."""
    with pytest.raises(ValueError, match="api_key_env"):
        make_config(tmp_path, provider="campus", base_url=CAMPUS[0])


def test_key_name_without_address_is_refused(tmp_path):
    """Otherwise the OpenAI client would send this key to OpenAI's own address."""
    with pytest.raises(ValueError, match="base_url"):
        make_config(tmp_path, provider="campus", api_key_env="CAMPUS_KEY")


@pytest.mark.parametrize("extra", [
    pytest.param(CAMPUS_SETTINGS, id="address-and-key-name"),
    pytest.param({"base_url": CAMPUS[0]}, id="address-only"),
])
def test_known_name_with_another_address_is_refused(tmp_path, extra):
    """``reanalysis init`` writes ``provider: "openrouter"``, which is easy to leave.

    With that name and another address, the tool cannot tell which service the
    person wants, and the plan could go to the wrong one.
    """
    with pytest.raises(ValueError, match="provider"):
        make_config(tmp_path, provider="openrouter", **extra)
