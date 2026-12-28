"""Tests for post-hoc outcome-label canonicalization."""
from __future__ import annotations

from pathlib import Path

from reanalysis_tool.outcome_registry import (
    OutcomeRegistry,
    canonical_outcome,
    load_registry,
)


class TestCanonicalOutcome:
    def test_primary_one_week_phrasings_collapse(self):
        labels = [
            "Primary (RQ1): average daily energy use, one week after first letter (Aug 22-28, 2018)",
            "avg_daily_kwh_week_1",
            "average daily energy use (kWh/day), one week (2018-08-22 to 2018-08-28)",
            "one_week_avg_daily",
        ]
        assert {canonical_outcome(x) for x in labels} == {"avg_daily_kwh|1 week"}

    def test_eight_week_distinct_from_week_eight(self):
        assert canonical_outcome("eight_week_avg_daily") == "avg_daily_kwh|8 week"
        assert canonical_outcome("average daily energy use, week 8 (2018-10-10 to 2018-10-16)") == "avg_daily_kwh|week 8"

    def test_subperiods(self):
        assert canonical_outcome("avg_daily_kwh_week_2") == "avg_daily_kwh|week 2"
        assert canonical_outcome("average daily energy use, first day") == "avg_daily_kwh|day 1"
        assert canonical_outcome("average daily energy use during the weeks 2-8") == "avg_daily_kwh|weeks 2 to 8"

    def test_unmappable_returns_empty(self):
        assert canonical_outcome("zzz qqq 123") == ""


class TestOutcomeRegistry:
    def test_resolve_then_persist(self, tmp_path: Path):
        path = tmp_path / "outcome_registry.jsonl"
        reg = OutcomeRegistry(path)
        assert reg.resolve("avg_daily_kwh_week_1") == "avg_daily_kwh|1 week"
        assert reg.stats["normalized"] == 1
        reg.flush()
        assert path.exists()

        # A fresh registry reads the persisted alias (no re-normalization).
        reg2 = OutcomeRegistry(path)
        assert reg2.resolve("avg_daily_kwh_week_1") == "avg_daily_kwh|1 week"
        assert reg2.stats["mapped"] == 1
        assert reg2.stats["normalized"] == 0

    def test_unmapped_fallback(self, tmp_path: Path):
        reg = OutcomeRegistry(tmp_path / "r.jsonl")
        key = reg.resolve("zzz qqq 123")
        assert key.startswith("unmapped|")
        assert reg.stats["unmapped"] == 1
        assert reg.unmapped_labels() == ["zzz qqq 123"]

    def test_load_registry_missing_file(self, tmp_path: Path):
        assert load_registry(tmp_path / "nope.jsonl") == {}

    def test_flush_is_append_only(self, tmp_path: Path):
        path = tmp_path / "outcome_registry.jsonl"
        r1 = OutcomeRegistry(path)
        r1.resolve("avg_daily_kwh_week_1")
        r1.flush()
        r2 = OutcomeRegistry(path)
        r2.resolve("eight_week_avg_daily")
        r2.flush()
        mapping = load_registry(path)
        assert mapping["avg_daily_kwh_week_1"] == "avg_daily_kwh|1 week"
        assert mapping["eight_week_avg_daily"] == "avg_daily_kwh|8 week"


class TestNameFirstResolution:
    def test_incidental_baseline_mention_does_not_override_window(self):
        # outcome name carries the window; "baseline" appears only as a covariate
        key = canonical_outcome(
            "average_daily_energy_kwh__day_1",
            "ITT effect on energy use on the first full day, controlling for baseline energy use",
        )
        assert key == "avg_daily_kwh|day 1"

    def test_estimand_supplies_missing_window(self):
        # outcome name has no window; the estimand description does
        key = canonical_outcome(
            "average_daily_energy_use_kwh",
            "Secondary: ITT effect on average daily energy use during outcome week 2 (7-day window)",
        )
        assert key == "avg_daily_kwh|week 2"

    def test_registry_composite_key_disambiguates_windowless_names(self, tmp_path: Path):
        reg = OutcomeRegistry(tmp_path / "r.jsonl")
        # same outcome label, different estimand -> different keys
        a = reg.resolve("average_daily_energy_use_kwh", "one week after receipt (Aug 22-28)")
        b = reg.resolve("average_daily_energy_use_kwh", "eight weeks after receipt (Aug 22-Oct 16)")
        assert a == "avg_daily_kwh|1 week"
        assert b == "avg_daily_kwh|8 week"


class TestSpecUnification:
    def _spec(self):
        return {
            "primary_outcome": "average daily energy use",
            "estimands": [
                {"outcome_column": "cumulative_kwh", "notes": "average daily energy use for one week (Aug 22-28, 2018)", "transformations": []},
                {"outcome_column": "cumulative_kwh", "notes": "average daily energy use for eight weeks (Aug 22-Oct 16, 2018)", "transformations": []},
            ],
        }

    def test_build_spec_index(self):
        from reanalysis_tool.outcome_registry import build_spec_index

        idx = build_spec_index(self._spec())
        assert idx["canonical_construct"] == "avg_daily_kwh"
        assert "1 week" in idx["plan_windows"] and "8 week" in idx["plan_windows"]

    def test_generic_construct_unifies_to_spec(self):
        from reanalysis_tool.outcome_registry import build_spec_index, unify_with_spec

        idx = build_spec_index(self._spec())
        key, cls = unify_with_spec("kwh|1 week", idx)
        assert key == "avg_daily_kwh|1 week"
        assert cls == "plan"

    def test_unknown_window_is_exploratory(self):
        from reanalysis_tool.outcome_registry import build_spec_index, unify_with_spec

        idx = build_spec_index(self._spec())
        key, cls = unify_with_spec("avg_daily_kwh|week 6", idx)
        assert key == "avg_daily_kwh|week 6"
        assert cls == "exploratory"

    def test_no_index_leaves_key_unchanged(self):
        from reanalysis_tool.outcome_registry import unify_with_spec

        key, cls = unify_with_spec("kwh|1 week", None)
        assert key == "kwh|1 week"
        assert cls == "exploratory"
