"""Aggregate run results into a synthesis report."""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from reanalysis_tool.config import Config


def synthesize(config: Config) -> tuple[dict[str, Any], str]:
    runs_root = Path(config.output.ai_work_dir) / "runs"
    if not runs_root.exists():
        raise FileNotFoundError("No runs directory found. Run the pipeline before synthesis.")

    results = []
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_tokens = 0
    total_cost = 0.0
    decision_audits: list[dict[str, Any]] = []

    for run_dir in sorted(runs_root.iterdir()):
        if not run_dir.is_dir():
            continue
        results_path = run_dir / "output" / "results.json"
        if not results_path.exists():
            continue
        try:
            data = json.loads(results_path.read_text(encoding="utf-8"))
            data["_run_dir"] = run_dir.name
            results.append(data)
        except json.JSONDecodeError:
            continue

        # Aggregate decision notes from results
        for r in data.get("primary_results", []):
            for note in r.get("decision_notes", []):
                decision_audits.append({
                    "run_id": run_dir.name,
                    "decision_point": "Agent choice",
                    "choice": note,
                })

        # Aggregate LLM usage from audit log
        audit_path = run_dir / "output" / "audit_log.json"
        if audit_path.exists():
            try:
                audit = json.loads(audit_path.read_text(encoding="utf-8"))
                usage = audit.get("llm_usage") or {}
                total_prompt_tokens += usage.get("prompt_tokens", 0)
                total_completion_tokens += usage.get("completion_tokens", 0)
                total_tokens += usage.get("total_tokens", 0)
                total_cost += usage.get("cost", 0.0)
            except json.JSONDecodeError:
                continue

    accepted = [r for r in results if r.get("validation_status") == "accepted"]
    rejected = [r for r in results if r.get("validation_status") in ("rejected", "failed_execution")]

    # Group estimates by estimand
    estimates_by_estimand: dict[str, list[float]] = defaultdict(list)
    for r in accepted:
        for result in r.get("primary_results", []):
            est = result.get("estimate")
            estimand = result.get("estimand") or "unspecified"
            if est is not None and not (isinstance(est, float) and (math.isnan(est) or abs(est) == float('inf'))):
                estimates_by_estimand[estimand].append(est)

    estimand_summaries = {}
    for estimand, estimates in estimates_by_estimand.items():
        mean = sum(estimates) / len(estimates) if estimates else None
        std = (
            sum((e - mean) ** 2 for e in estimates) / len(estimates)
        ) ** 0.5 if estimates else None
        estimand_summaries[estimand] = {
            "count": len(estimates),
            "mean_estimate": mean,
            "std_estimate": std,
            "median_estimate": _median(estimates),
            "ci_95": _percentile_ci(estimates),
            "raw_estimates": estimates,
        }

    summary = {
        "schema_version": "1.0",
        "total_runs": len(results),
        "accepted_runs": len(accepted),
        "rejected_runs": len(rejected),
        "acceptance_rate": len(accepted) / len(results) if results else 0.0,
        "rejection_reasons": [r.get("error", "unknown") for r in rejected],
        "estimates_by_estimand": estimand_summaries,
        "total_llm_usage": {
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "total_tokens": total_tokens,
            "estimated_cost": round(total_cost, 6),
            "currency": "USD",
        },
        "decision_audit_summary": _summarize_decisions(decision_audits),
    }

    report = _build_report(summary, config, accepted)
    return summary, report


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    s = sorted(values)
    n = len(s)
    if n % 2 == 1:
        return s[n // 2]
    return (s[n // 2 - 1] + s[n // 2]) / 2.0


def _percentile_ci(values: list[float], alpha: float = 0.05) -> list[float] | None:
    if not values:
        return None
    s = sorted(values)
    n = len(s)
    low_idx = int(alpha / 2 * n)
    high_idx = int((1 - alpha / 2) * n) - 1
    low_idx = max(low_idx, 0)
    if high_idx >= n:
        high_idx = n - 1
    low_idx = min(low_idx, high_idx)
    return [s[low_idx], s[high_idx]]


def _summarize_decisions(decision_audits: list[dict[str, Any]]) -> dict[str, Any]:
    if not decision_audits:
        return {"total_decisions": 0, "decision_points": []}

    points: dict[str, list[str]] = {}
    for item in decision_audits:
        dp = item.get("decision_point", "unknown")
        choice = item.get("choice", "unknown")
        points.setdefault(dp, []).append(choice)

    decision_points = []
    for dp, choices in sorted(points.items()):
        counter = Counter(choices)
        decision_points.append({
            "decision_point": dp,
            "unique_choices": len(counter),
            "choice_counts": dict(counter),
            "runs": len(choices),
        })

    return {
        "total_decisions": len(decision_audits),
        "decision_points": decision_points,
    }


def _load_plan_contract(config: Config) -> dict[str, Any]:
    path = Path(config.output.ai_work_dir) / "plan_contract.json"
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except (json.JSONDecodeError, OSError):
        pass
    return {}


def _load_data_inventory(config: Config) -> dict[str, Any]:
    path = Path(config.output.ai_work_dir) / "data_inventory.json"
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except (json.JSONDecodeError, OSError):
        pass
    return {}


def _build_report(summary: dict[str, Any], config: Config, accepted: list[dict[str, Any]]) -> str:
    lines = [
        "# Synthesis Report",
        "",
        "## Overview",
        "",
        f"- **Project:** {config.project_name}",
        f"- **Runs executed:** {summary['total_runs']} ({summary['accepted_runs']} accepted, {summary['rejected_runs']} rejected)",
        f"- **Acceptance rate:** {summary['acceptance_rate']:.1%}",
        f"- **LLM cost:** ${summary['total_llm_usage']['estimated_cost']:.4f}",
        "",
        "## Estimates by Estimand",
        "",
    ]

    for estimand, est_summary in summary.get("estimates_by_estimand", {}).items():
        lines.append(f"### {estimand}")
        lines.append(f"- Count: {est_summary['count']}")
        if est_summary["mean_estimate"] is not None:
            lines.append(f"- Mean: {est_summary['mean_estimate']:.4f}")
            lines.append(f"- Std: {est_summary['std_estimate']:.4f}")
            lines.append(f"- Median: {est_summary['median_estimate']:.4f}")
            if est_summary.get("ci_95"):
                lines.append(f"- 95% CI: [{est_summary['ci_95'][0]:.4f}, {est_summary['ci_95'][1]:.4f}]")
        lines.append("")

    lines.extend([
        "## Decision Audit",
        "",
    ])

    decision_points = summary.get("decision_audit_summary", {}).get("decision_points", [])
    if decision_points:
        lines.append("| Decision Point | Unique Choices | Choice Counts |")
        lines.append("|----------------|----------------|---------------|")
        for dp in decision_points:
            lines.append(f"| {dp['decision_point']} | {dp['unique_choices']} | {dp['choice_counts']} |")
    else:
        lines.append("No decision audit entries captured.")

    lines.extend([
        "",
        "## Rejection Reasons",
        "",
    ])

    if summary["rejection_reasons"]:
        for reason in summary["rejection_reasons"]:
            lines.append(f"- {reason}")
    else:
        lines.append("No rejection reasons.")

    return "\n".join(lines)
