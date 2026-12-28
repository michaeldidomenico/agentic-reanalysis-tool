"""Synthesizer robustness against bare-array / malformed run outputs."""
from __future__ import annotations

import json
from pathlib import Path

from reanalysis_tool.synthesizer import _clean_primary_results, _load_run_result

VALID = {
    "outcome": "y", "estimate": -0.5, "standard_error": 0.1, "p_value": 0.01,
    "n_analytic": 100, "confidence_interval": [-0.7, -0.3],
    "model_summary": "OLS", "estimand": "ATE", "decision_notes": ["complete case"],
}


def _run(tmp_path: Path, name: str = "run_0001") -> Path:
    rd = tmp_path / name
    (rd / "output").mkdir(parents=True)
    return rd


def test_bare_array_is_normalized(tmp_path: Path):
    rd = _run(tmp_path)
    (rd / "output" / "results.json").write_text(json.dumps([VALID]), encoding="utf-8")
    data = _load_run_result(rd)
    assert data is not None
    assert data["_run_dir"] == "run_0001"
    assert data["validation_status"] == "accepted"
    assert data["primary_results"][0]["estimate"] == -0.5


def test_string_decision_notes_are_coerced(tmp_path: Path):
    rd = _run(tmp_path)
    rec = dict(VALID, decision_notes="complete case")
    (rd / "output" / "results.json").write_text(json.dumps([rec]), encoding="utf-8")
    data = _load_run_result(rd)
    assert data["primary_results"][0]["decision_notes"] == ["complete case"]


def test_run_result_json_takes_precedence(tmp_path: Path):
    rd = _run(tmp_path)
    (rd / "output" / "run_result.json").write_text(
        json.dumps({"validation_status": "rejected", "primary_results": []}),
        encoding="utf-8",
    )
    (rd / "output" / "results.json").write_text(json.dumps([VALID]), encoding="utf-8")
    data = _load_run_result(rd)
    assert data["validation_status"] == "rejected"


def test_missing_results_returns_none(tmp_path: Path):
    rd = _run(tmp_path)
    assert _load_run_result(rd) is None


def test_malformed_records_are_dropped(tmp_path: Path):
    rd = _run(tmp_path)
    non_numeric = {"outcome": "z", "estimate": "oops", "decision_notes": []}
    (rd / "output" / "results.json").write_text(
        json.dumps([VALID, non_numeric, "junk"]), encoding="utf-8",
    )
    data = _load_run_result(rd)
    assert len(data["primary_results"]) == 1
    assert data["primary_results"][0]["outcome"] == "y"


def test_clean_primary_results_handles_non_list():
    assert _clean_primary_results("not a list") == []
    assert _clean_primary_results(None) == []
