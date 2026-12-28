"""Unit tests for the OpenCode runner's result normalization (no API key)."""
from __future__ import annotations

import json
from pathlib import Path

from reanalysis_tool.opencode_runner import run_opencode

VALID_ARRAY = [
    {
        "outcome": "energy_kwh",
        "estimate": -0.5,
        "standard_error": 0.1,
        "p_value": 0.01,
        "n_analytic": 100,
        "confidence_interval": [-0.7, -0.3],
        "model_summary": "OLS with HC2",
        "estimand": "ATE",
        "decision_notes": ["complete case"],
    }
]


def _workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "run_0001"
    (ws / "output").mkdir(parents=True)
    return ws


def test_normalizes_bare_array_to_wrapper(tmp_path: Path):
    ws = _workspace(tmp_path)
    (ws / "output" / "results.json").write_text(json.dumps(VALID_ARRAY), encoding="utf-8")

    # /bin/true exits 0 without touching the pre-seeded results.json.
    result = run_opencode(ws, None, opencode_bin="/bin/true", timeout=10, settle_stable_for=0.05)

    assert result["validation_status"] == "accepted"
    assert result["run_id"] == "run_0001"
    assert len(result["primary_results"]) == 1

    on_disk = json.loads((ws / "output" / "results.json").read_text())
    assert on_disk["validation_status"] == "accepted"
    assert on_disk["primary_results"][0]["estimate"] == -0.5


def test_accepts_wrapper_shape(tmp_path: Path):
    ws = _workspace(tmp_path)
    wrapper = {"validation_status": "accepted", "primary_results": VALID_ARRAY}
    (ws / "output" / "results.json").write_text(json.dumps(wrapper), encoding="utf-8")

    result = run_opencode(ws, None, opencode_bin="/bin/true", timeout=10, settle_stable_for=0.05)
    assert result["validation_status"] == "accepted"
    assert len(result["primary_results"]) == 1


def test_missing_results_is_failed_execution(tmp_path: Path):
    ws = _workspace(tmp_path)
    result = run_opencode(ws, None, opencode_bin="/bin/true", timeout=10,
                          settle_timeout=0.2)
    assert result["validation_status"] == "failed_execution"
    assert "results.json" in result["error"]


def test_invalid_json_is_failed_execution(tmp_path: Path):
    ws = _workspace(tmp_path)
    (ws / "output" / "results.json").write_text("not json", encoding="utf-8")
    result = run_opencode(ws, None, opencode_bin="/bin/true", timeout=10, settle_stable_for=0.05)
    assert result["validation_status"] == "failed_execution"
    assert "valid JSON" in result["error"]


def test_bad_estimate_is_rejected(tmp_path: Path):
    ws = _workspace(tmp_path)
    bad = [dict(VALID_ARRAY[0], estimate=float("nan"))]
    (ws / "output" / "results.json").write_text(json.dumps(bad), encoding="utf-8")
    result = run_opencode(ws, None, opencode_bin="/bin/true", timeout=10, settle_stable_for=0.05)
    assert result["validation_status"] == "rejected"


def test_missing_binary_is_failed_execution(tmp_path: Path):
    ws = _workspace(tmp_path)
    result = run_opencode(ws, None, opencode_bin="/nonexistent/opencode", timeout=10)
    assert result["validation_status"] == "failed_execution"
    assert "launch" in result["error"].lower()


def test_wait_for_quiescence_returns_when_stable(tmp_path: Path):
    from reanalysis_tool.opencode_runner import _wait_for_quiescence

    (tmp_path / "output").mkdir()
    (tmp_path / "output" / "results.json").write_text("[]", encoding="utf-8")
    assert _wait_for_quiescence(tmp_path, timeout=10, stable_for=0.1, poll=0.02) is True


def test_wait_for_quiescence_ignores_runner_owned_files(tmp_path: Path):
    from reanalysis_tool.opencode_runner import _wait_for_quiescence

    (tmp_path / "output").mkdir()
    # Runner-owned files should not count as agent activity.
    (tmp_path / "output" / "opencode_stdout.txt").write_text("x", encoding="utf-8")
    (tmp_path / "output" / "run_result.json").write_text("{}", encoding="utf-8")
    assert _wait_for_quiescence(tmp_path, timeout=10, stable_for=0.1, poll=0.02) is True


def test_run_prompt_inlines_absolute_workspace_paths(tmp_path: Path):
    from reanalysis_tool.opencode_runner import _build_run_prompt

    ws = tmp_path / "run_0001"
    (ws / "work").mkdir(parents=True)
    prompt = _build_run_prompt(ws, has_spec=False)
    assert str(ws.resolve()) in prompt
    assert str((ws / "plan_text.md").resolve()) in prompt
    assert "Do NOT explore the surrounding repository" in prompt
    assert "Do NOT ask questions" in prompt
    assert "analysis_spec.json" not in prompt  # not advertised when absent

    (ws / "work" / "analysis_spec.json").write_text("{}", encoding="utf-8")
    prompt_with_spec = _build_run_prompt(ws, has_spec=True)
    assert "analysis_spec.json" in prompt_with_spec


def test_drops_invalid_secondary_but_keeps_valid(tmp_path: Path):
    ws = _workspace(tmp_path)
    bad = {"outcome": "secondary", "estimate": None, "standard_error": 0.1,
           "p_value": 0.5, "n_analytic": 10, "confidence_interval": [0, 0]}
    (ws / "output" / "results.json").write_text(
        json.dumps(VALID_ARRAY + [bad]), encoding="utf-8",
    )
    result = run_opencode(ws, None, opencode_bin="/bin/true", timeout=10,
                          settle_stable_for=0.05)
    assert result["validation_status"] == "accepted"
    assert len(result["primary_results"]) == 1
    assert result["primary_results"][0]["outcome"] == "energy_kwh"
    assert result["dropped_results"]  # the invalid record is recorded


def test_all_records_invalid_is_rejected(tmp_path: Path):
    ws = _workspace(tmp_path)
    bad = {"outcome": "y", "estimate": None, "standard_error": 0.1, "p_value": 0.5,
           "n_analytic": 10, "confidence_interval": [0, 0]}
    (ws / "output" / "results.json").write_text(json.dumps([bad]), encoding="utf-8")
    result = run_opencode(ws, None, opencode_bin="/bin/true", timeout=10,
                          settle_stable_for=0.05)
    assert result["validation_status"] == "rejected"
