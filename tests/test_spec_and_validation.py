"""Unit tests for spec-enforced pipeline components (no API key required)."""
from __future__ import annotations

import json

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
        ok, _reason = rec.check_finite()
        assert ok is True

    def test_rejects_nan_estimate(self):
        from reanalysis_tool.result_validator import validate_run_output_lenient

        records, dropped = validate_run_output_lenient([{
            "outcome": "y",
            "estimate": float("nan"),
            "standard_error": 0.1,
            "p_value": 0.01,
            "n_analytic": 100,
            "confidence_interval": [0.3, 0.7],
        }])
        assert records == []
        assert any("NaN" in d for d in dropped)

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
        from reanalysis_tool.result_validator import validate_run_output_lenient

        records, dropped = validate_run_output_lenient([{
            "outcome": "y",
            "estimate": 0.5,
            "standard_error": 0.1,
            "p_value": 0.01,
            "n_analytic": 0,
            "confidence_interval": [0.3, 0.7],
        }])
        assert records == []
        assert dropped

    def test_wraps_dict_to_list(self):
        from reanalysis_tool.result_validator import validate_run_output_lenient

        records, dropped = validate_run_output_lenient({
            "outcome": "y",
            "estimate": 0.5,
            "standard_error": 0.1,
            "p_value": 0.01,
            "n_analytic": 50,
            "confidence_interval": [0.2, 0.8],
        })
        assert dropped == []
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


def test_decision_notes_string_is_coerced_to_list():
    from reanalysis_tool.result_validator import validate_run_output_lenient

    records, dropped = validate_run_output_lenient([{
        "outcome": "y",
        "estimate": 0.5,
        "standard_error": 0.1,
        "p_value": 0.01,
        "n_analytic": 100,
        "confidence_interval": [0.3, 0.7],
        "decision_notes": "complete case analysis",
    }])
    assert dropped == []
    assert records[0].decision_notes == ["complete case analysis"]


def test_decision_notes_null_is_coerced_to_empty_list():
    from reanalysis_tool.result_validator import validate_run_output_lenient

    records, dropped = validate_run_output_lenient([{
        "outcome": "y",
        "estimate": 0.5,
        "standard_error": 0.1,
        "p_value": 0.01,
        "n_analytic": 100,
        "confidence_interval": [0.3, 0.7],
        "decision_notes": None,
    }])
    assert dropped == []
    assert records[0].decision_notes == []


def test_lenient_validator_keeps_valid_drops_invalid():
    from reanalysis_tool.result_validator import validate_run_output_lenient

    good = {"outcome": "y", "estimate": 0.5, "standard_error": 0.1, "p_value": 0.01,
            "n_analytic": 100, "confidence_interval": [0.3, 0.7]}
    bad = {"outcome": "z", "estimate": None, "standard_error": 0.1, "p_value": 0.5,
           "n_analytic": 10, "confidence_interval": [0, 0]}
    records, dropped = validate_run_output_lenient([good, bad])
    assert len(records) == 1
    assert records[0].outcome == "y"
    assert len(dropped) == 1


def test_lenient_validator_all_invalid_returns_empty():
    from reanalysis_tool.result_validator import validate_run_output_lenient

    records, dropped = validate_run_output_lenient({"outcome": "y", "estimate": None})
    assert records == []
    assert dropped


def test_non_string_metadata_is_coerced():
    from reanalysis_tool.result_validator import validate_run_output_lenient

    rec = {"outcome": "y", "estimate": 0.5, "standard_error": 0.1, "p_value": 0.01,
           "n_analytic": 100, "confidence_interval": [0.3, 0.7],
           "model_summary": {"formula": "y ~ x"}, "estimand": 42}
    records, dropped = validate_run_output_lenient([rec])
    assert dropped == []
    assert records[0].model_summary == "{'formula': 'y ~ x'}"
    assert records[0].estimand == "42"
