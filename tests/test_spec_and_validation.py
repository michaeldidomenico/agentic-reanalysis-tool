"""Unit tests for spec-enforced pipeline components (no API key required)."""
from __future__ import annotations

import json

import pytest

from reanalysis_tool.prompts import (
    _STATS_MODELS_CHEATSHEET,
    code_generation_prompt_with_spec,
    debug_fix_prompt_with_spec,
)


# ---------------------------------------------------------------------------
# AnalysisSpec model tests
# ---------------------------------------------------------------------------

class TestAnalysisSpecModels:
    def _make_minimal_spec(self):
        return {
            "schema_version": "1.0",
            "spec_id": "",
            "plan_id": "test-plan",
            "primary_outcome": "energy_kwh",
            "estimands": [
                {
                    "outcome_column": "energy_kwh",
                    "treatment_column": "intervention_arm",
                    "model_family": "OLS",
                    "covariates": ["baseline_usage"],
                    "fixed_effects": [],
                    "vcov_type": "HC2",
                    "cluster_variable": None,
                    "exclusion_rules": [],
                    "transformations": [],
                    "notes": "",
                }
            ],
            "decision_notes": [],
        }

    def test_spec_roundtrips_json(self):
        from reanalysis_tool.spec_generator import AnalysisSpec

        spec = AnalysisSpec.model_validate(self._make_minimal_spec())
        dumped = json.loads(spec.model_dump_json())
        assert dumped["estimands"][0]["outcome_column"] == "energy_kwh"
        assert dumped["primary_outcome"] == "energy_kwh"

    def test_required_columns_collects_all_refs(self):
        from reanalysis_tool.spec_generator import AnalysisSpec

        spec = AnalysisSpec.model_validate({
            **self._make_minimal_spec(),
            "estimands": [{
                "outcome_column": "y",
                "treatment_column": "x",
                "model_family": "OLS",
                "covariates": ["c1", "c2"],
                "fixed_effects": ["fe_block"],
                "vcov_type": "cluster",
                "cluster_variable": "block_id",
                "exclusion_rules": [{"description": "exclude n/a", "column": "status", "operation": "== 1"}],
                "transformations": [{"source_column": "pre_raw", "target_name": "pre_z", "transformation": "z-score"}],
                "notes": "",
            }],
        })

        cols = spec.required_columns
        assert "y" in cols
        assert "x" in cols
        assert "c1" in cols
        assert "c2" in cols
        assert "fe_block" in cols
        assert "block_id" in cols
        assert "status" in cols
        assert "pre_raw" in cols

    def test_spec_multiple_estimands(self):
        from reanalysis_tool.spec_generator import AnalysisSpec

        spec = AnalysisSpec.model_validate({
            **self._make_minimal_spec(),
            "primary_outcome": "y",
            "estimands": [
                {"outcome_column": "y", "treatment_column": "t", "model_family": "OLS",
                 "covariates": [], "fixed_effects": [], "vcov_type": "nonrobust",
                 "cluster_variable": None, "exclusion_rules": [], "transformations": [], "notes": ""},
                {"outcome_column": "z", "treatment_column": "t", "model_family": "logistic",
                 "covariates": ["age"], "fixed_effects": [], "vcov_type": "HC3",
                 "cluster_variable": None, "exclusion_rules": [], "transformations": [], "notes": ""},
            ],
        })
        assert len(spec.estimands) == 2
        assert "y" in spec.required_columns
        assert "z" in spec.required_columns
        assert "age" in spec.required_columns


# ---------------------------------------------------------------------------
# ResultRecord validation tests
# ---------------------------------------------------------------------------

class TestResultRecordValidation:
    def test_valid_record(self):
        from reanalysis_tool.result_validator import ResultRecord

        rec = ResultRecord.model_validate({
            "outcome": "y",
            "estimate": 0.5,
            "standard_error": 0.1,
            "p_value": 0.01,
            "n_analytic": 100,
            "confidence_interval": [0.3, 0.7],
            "model_summary": "OLS",
            "estimand": "ATE",
        })
        ok, reason = rec.check_finite()
        assert ok is True

    def test_rejects_nan_estimate(self):
        from reanalysis_tool.result_validator import ResultRecord, validate_run_output

        _, err = validate_run_output([{
            "outcome": "y",
            "estimate": float("nan"),
            "standard_error": 0.1,
            "p_value": 0.01,
            "n_analytic": 100,
            "confidence_interval": [0.3, 0.7],
        }])
        assert "NaN" in err

    def test_rejects_zero_se(self):
        from reanalysis_tool.result_validator import ResultRecord

        rec = ResultRecord.model_validate({
            "outcome": "y",
            "estimate": 0.5,
            "standard_error": 0.0,
            "p_value": 0.01,
            "n_analytic": 100,
            "confidence_interval": [0.3, 0.7],
        })
        ok, reason = rec.check_finite()
        assert ok is False
        assert "zero" in reason.lower()

    def test_rejects_inverted_ci(self):
        from reanalysis_tool.result_validator import ResultRecord

        rec = ResultRecord.model_validate({
            "outcome": "y",
            "estimate": 0.5,
            "standard_error": 0.1,
            "p_value": 0.01,
            "n_analytic": 100,
            "confidence_interval": [0.9, 0.1],
        })
        ok, reason = rec.check_finite()
        assert ok is False
        assert "lower" in reason.lower()

    def test_rejects_non_positive_n(self):
        from reanalysis_tool.result_validator import validate_run_output

        _, err = validate_run_output([{
            "outcome": "y",
            "estimate": 0.5,
            "standard_error": 0.1,
            "p_value": 0.01,
            "n_analytic": 0,
            "confidence_interval": [0.3, 0.7],
        }])
        assert err != ""

    def test_wraps_dict_to_list(self):
        from reanalysis_tool.result_validator import validate_run_output

        records, err = validate_run_output({
            "outcome": "y",
            "estimate": 0.5,
            "standard_error": 0.1,
            "p_value": 0.01,
            "n_analytic": 50,
            "confidence_interval": [0.2, 0.8],
        })
        assert err == ""
        assert len(records) == 1


# ---------------------------------------------------------------------------
# Spec-audit tests
# ---------------------------------------------------------------------------

class TestAuditSpecVsCode:
    def _minimal_spec(self):
        return {
            "schema_version": "1.0",
            "plan_id": "t",
            "primary_outcome": "y",
            "estimands": [{
                "outcome_column": "y",
                "treatment_column": "x",
                "model_family": "OLS",
                "covariates": ["z"],
                "fixed_effects": ["group"],
                "vcov_type": "HC2",
                "cluster_variable": None,
                "exclusion_rules": [],
                "transformations": [],
                "notes": "",
            }],
            "decision_notes": [],
        }

    def test_clean_code_passes(self):
        from reanalysis_tool.result_validator import audit_spec_vs_code

        code = """
import statsmodels.formula.api as smf
df = df.dropna(subset=["y", "x", "z"])
res = smf.ols("y ~ x + z", data=df).fit(cov_type="HC2")
"""
        findings = audit_spec_vs_code(self._minimal_spec(), code)
        critical = [f for f in findings if f.severity == "critical"]
        assert len(critical) == 0

    def test_missing_outcome_is_critical(self):
        from reanalysis_tool.result_validator import audit_spec_vs_code

        code = """
import statsmodels.formula.api as smf
res = smf.ols("wrong ~ x", data=df).fit()
"""
        findings = audit_spec_vs_code(self._minimal_spec(), code)
        critical = [f for f in findings if f.severity == "critical"]
        assert len(critical) >= 1
        assert any("y" in f.message for f in critical)

    def test_missing_covariate_is_warning(self):
        from reanalysis_tool.result_validator import audit_spec_vs_code

        code = """
import statsmodels.formula.api as smf
res = smf.ols("y ~ x", data=df).fit()
"""
        findings = audit_spec_vs_code(self._minimal_spec(), code)
        warnings = [f for f in findings if f.severity == "warning"]
        assert any("z" in f.message for f in warnings)

    def test_no_estimands_is_critical(self):
        from reanalysis_tool.result_validator import audit_spec_vs_code

        findings = audit_spec_vs_code({"estimands": []}, "")
        assert any(f.severity == "critical" for f in findings)


# ---------------------------------------------------------------------------
# Prompt rendering tests
# ---------------------------------------------------------------------------

class TestPromptRendering:
    def test_cheatsheet_present_in_module(self):
        assert "smf.ols" in _STATS_MODELS_CHEATSHEET
        assert "HC2" in _STATS_MODELS_CHEATSHEET
        assert "C(col)" in _STATS_MODELS_CHEATSHEET

    def test_spec_prompt_includes_canonical_block(self):
        spec = {
            "schema_version": "1.0",
            "plan_id": "t",
            "primary_outcome": "y",
            "estimands": [{
                "outcome_column": "y",
                "treatment_column": "x",
                "model_family": "OLS",
                "covariates": [],
                "fixed_effects": [],
                "vcov_type": "nonrobust",
                "cluster_variable": None,
                "exclusion_rules": [],
                "transformations": [],
                "notes": "",
            }],
            "decision_notes": [],
        }
        prompt = code_generation_prompt_with_spec(
            plan_extraction="# Plan",
            data_inventory={},
            data_profile="# Profile",
            data_path="/tmp/data.csv",
            archetype_id="frequentist_econometrician",
            analysis_spec=spec,
        )
        assert "Canonical Analysis Specification" in prompt
        assert "_STATS_MODELS_CHEATSHEET" not in prompt  # rendered, not literal
        assert '"y"' in prompt or "y" in prompt

    def test_legacy_prompt_unchanged(self):
        from reanalysis_tool.prompts import code_generation_prompt

        prompt = code_generation_prompt(
            plan_extraction="# P",
            data_inventory={},
            data_profile="# DP",
            data_path="/tmp/d.csv",
            archetype_id="frequentist_econometrician",
        )
        assert isinstance(prompt, str)
        assert len(prompt) > 100

    def test_debug_fix_with_spec(self):
        prompt = debug_fix_prompt_with_spec(
            plan_extraction="# P",
            data_inventory={},
            data_profile="# DP",
            data_path="/tmp/d.csv",
            failed_code="print(1)",
            error_message="KeyError",
            archetype_id="frequentist_econometrician",
            analysis_spec={"estimands": []},
        )
        assert "Canonical Analysis Specification" in prompt
        assert "Fix the code" in prompt
