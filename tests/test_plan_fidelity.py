"""Tests for analyst temperature wiring and plan-fidelity conformance gating."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from reanalysis_tool.orchestrator import _write_opencode_config

# ---------------------------------------------------------------------------
# Temperature wiring: run-scoped OpenCode config
# ---------------------------------------------------------------------------

class TestOpenCodeConfigWriter:
    def test_writes_provider_body_temperature(self, tmp_path: Path):
        _write_opencode_config(tmp_path, "openrouter", 0.7)
        payload = json.loads((tmp_path / "opencode.json").read_text())
        assert payload["providers"]["openrouter"]["body"]["temperature"] == 0.7

    def test_none_temperature_writes_nothing(self, tmp_path: Path):
        _write_opencode_config(tmp_path, "openrouter", None)
        assert not (tmp_path / "opencode.json").exists()


# ---------------------------------------------------------------------------
# Conformance auditor
# ---------------------------------------------------------------------------

def _fake_response(content: str):
    resp = MagicMock()
    resp.choices[0].message.content = content
    return resp


class TestConformanceAuditor:
    def test_skip_without_api_key(self):
        from reanalysis_tool.conformance import check_conformance

        with patch.dict("os.environ", {}, clear=True):
            out = check_conformance("# plan", "print(1)", "m")
        assert out["conforms"] is True
        assert out["skipped"] is True

    def test_parses_conforming_json(self):
        from reanalysis_tool.conformance import check_conformance

        client = MagicMock()
        client.chat.completions.create.return_value = _fake_response(
            '{"conforms": true, "violations": [], "reasoning": "ok"}'
        )
        with patch("reanalysis_tool.conformance.OpenAI", return_value=client):
            out = check_conformance("# plan", "print(1)", "m", api_key="k")
        assert out["conforms"] is True
        assert out["skipped"] is False

    def test_parses_nonconforming_json(self):
        from reanalysis_tool.conformance import check_conformance

        client = MagicMock()
        client.chat.completions.create.return_value = _fake_response(
            '{"conforms": false, "violations": ["omits HC2 SEs"], "reasoning": "plan explicit"}'
        )
        with patch("reanalysis_tool.conformance.OpenAI", return_value=client):
            out = check_conformance("# plan", "print(1)", "m", api_key="k")
        assert out["conforms"] is False
        assert out["violations"] == ["omits HC2 SEs"]

    def test_degrades_gracefully_on_error(self):
        from reanalysis_tool.conformance import check_conformance

        client = MagicMock()
        client.chat.completions.create.side_effect = RuntimeError("boom")
        with patch("reanalysis_tool.conformance.OpenAI", return_value=client):
            out = check_conformance("# plan", "print(1)", "m", api_key="k")
        assert out["conforms"] is True
        assert out["skipped"] is True

    def test_respects_custom_provider_settings(self):
        from reanalysis_tool.conformance import check_conformance

        client = MagicMock()
        client.chat.completions.create.return_value = _fake_response(
            '{"conforms": true, "violations": [], "reasoning": "ok"}'
        )
        with patch.dict("os.environ", {"MY_KEY": "k"}, clear=True), \
                patch("reanalysis_tool.conformance.OpenAI", return_value=client) as mock_openai:
            out = check_conformance(
                "# plan", "print(1)", "m",
                api_key_env="MY_KEY", base_url="http://localhost:11434/v1",
            )
        assert out["skipped"] is False
        assert mock_openai.call_args.kwargs["base_url"] == "http://localhost:11434/v1"


# ---------------------------------------------------------------------------
# Runner gating on non-conformance
# ---------------------------------------------------------------------------

VALID = [{
    "outcome": "y", "estimate": -0.5, "standard_error": 0.1, "p_value": 0.01,
    "n_analytic": 100, "confidence_interval": [-0.7, -0.3],
    "model_summary": "OLS", "estimand": "ATE", "decision_notes": [],
}]


def _seed_ws(tmp_path: Path) -> Path:
    ws = tmp_path / "run_0001"
    (ws / "output").mkdir(parents=True)
    (ws / "output" / "results.json").write_text(json.dumps(VALID))
    (ws / "output" / "generated_code.py").write_text("print(1)\n")
    (ws / "plan_text.md").write_text("# Plan\n")
    return ws


def _config():
    return SimpleNamespace(
        llm=SimpleNamespace(
            plan_model="plan-model",
            conformance_model=None,
            base_url="https://openrouter.ai/api/v1",
            api_key_env="OPENROUTER_API_KEY",
        )
    )


class TestRunnerConformanceGate:
    def test_rejects_on_explicit_plan_conflict(self, tmp_path: Path):
        from reanalysis_tool import opencode_runner

        ws = _seed_ws(tmp_path)
        audit = {"conforms": False, "violations": ["ignores explicit exclusion"],
                 "reasoning": "", "skipped": False}
        with patch("reanalysis_tool.conformance.check_conformance", return_value=audit), \
                patch.object(opencode_runner, "audit_spec_vs_code", return_value=[]):
            result = opencode_runner.run_opencode(
                ws, None, opencode_bin="/bin/true", timeout=10,
                settle_stable_for=0.05, config=_config(),
            )
        assert result["validation_status"] == "rejected"
        assert "Plan conformance failed" in result["error"]

    def test_accepts_when_conforming(self, tmp_path: Path):
        from reanalysis_tool import opencode_runner

        ws = _seed_ws(tmp_path)
        audit = {"conforms": True, "violations": [], "reasoning": "", "skipped": False}
        with patch("reanalysis_tool.conformance.check_conformance", return_value=audit):
            result = opencode_runner.run_opencode(
                ws, None, opencode_bin="/bin/true", timeout=10,
                settle_stable_for=0.05, config=_config(),
            )
        assert result["validation_status"] == "accepted"

    def test_skips_conformance_when_disabled(self, tmp_path: Path):
        from reanalysis_tool import opencode_runner

        ws = _seed_ws(tmp_path)
        with patch("reanalysis_tool.conformance.check_conformance") as mock_check:
            result = opencode_runner.run_opencode(
                ws, None, opencode_bin="/bin/true", timeout=10,
                settle_stable_for=0.05, config=_config(), conformance=False,
            )
        mock_check.assert_not_called()
        assert result["validation_status"] == "accepted"
