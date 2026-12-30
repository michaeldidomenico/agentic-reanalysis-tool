# Agentic Reanalysis Tool — Workplan

## 1. Purpose

Estimate **researcher-decision uncertainty** in a pre-analysis plan. Given one
analysis plan and one raw dataset, the tool executes the plan many times,
independently. Each run is driven by an AI analyst that must follow anything the
plan states **explicitly** but is free to choose wherever the plan is ambiguous
or silent. The tool then summarizes how estimates and analytic choices vary
across runs. The analysis plan is always the source of truth.

Design goals:
- Minimal end-user setup: an LLM key, paths to plan/data, number of runs.
- Per-run independence: each run sees only the shared plan + data.
- Faithful execution, no silent fallbacks: a run that cannot be fixed fails.
- Plan fidelity enforced; analyst discretion preserved where the plan is silent.
- Reproducible infrastructure with genuine, intended stochasticity from sampling.

Input scope (PoC): plans as PDF/DOCX; raw data as CSV/Excel/Parquet.
Output scope: per-run results/code/decisions; cross-run synthesis with estimate
distributions and decision patterns.

---

## 2. Current Architecture

OpenCode is the **execution harness**: one OpenCode agent session is launched per
run. Python owns orchestration, contracts, and synthesis.

### 2.1 Pipeline stages (CLI)

`reanalysis init | validate-config | inventory | run | synthesize | run-all`

1. `inventory` — deterministic data inspection → `ai_work/data_inventory.json`.
2. `run` — for N runs: prepare an isolated workspace, dispatch an OpenCode agent,
   normalize and validate its output, record cost/usage.
3. `synthesize` — aggregate accepted runs into a summary and a report.

A small state machine (`access_control.py`) gates stage order via the presence of
`data_inventory.json`, `runs/`, and `synthesis/final_report.md`.

### 2.2 Modules (`src/reanalysis_tool/`)

| Module | Responsibility |
|---|---|
| `cli.py` | Command surface; config auto-discovery; per-stage wiring |
| `config.py` | Pydantic config + path resolution |
| `access_control.py` | Stage state machine |
| `data_inventory.py` | Deterministic data inspection + `compact_schema_summary()` (≤1000 rows) |
| `plan_parser.py` | Deterministic text extraction from PDF/DOCX (`_extract_text`) |
| `orchestrator.py` | Per-run workspace prep, thread pool, pluggable **runner seam** |
| `opencode_runner.py` | Launch/dispatch an OpenCode agent; quiescence wait; normalize results; usage, security, spec-audit, conformance |
| `spec_generator.py` | Canonical `AnalysisSpec` (Pydantic) + LLM extraction (once per batch) |
| `conformance.py` | LLM plan-fidelity auditor — flags **explicit** plan contradictions only |
| `result_validator.py` | `ResultRecord` schema; lenient per-record validation; spec-vs-code audit |
| `security_scanner.py` | AST scan for dangerous operations |
| `outcome_registry.py` | Post-hoc canonicalization of free-text outcome labels (+ spec unification) |
| `synthesizer.py` | Per-run aggregation, decision themes, report (histograms/outliers) |
| `workspace.py` | Workspace creation helper (used by tests) |
| `archetypes.py` | Researcher archetypes — **currently inert** (see §5) |

### 2.3 Per-run data flow

```
reanalysis inventory → ai_work/data_inventory.json
reanalysis run       → for each run (parallel):
    orchestrator._prepare_workspace:
        plan_text.md                     (shared, verbatim)
        work/compact_schema.json         (shared)
        work/analysis_spec.json          (optional, shared this batch, advisory)
        TASK.md                          (per-run instructions)
        opencode.json                    (run-scoped: analyst temperature)
        input/                           (symlinked raw data + plan)
    opencode_runner.run_opencode:
        opencode run --auto [--standalone] --format json   (cwd = run dir)
        wait for workspace quiescence → read output/results.json
        validate → write output/run_result.json (canonical) + results.json
        parse usage; AST security scan; spec-vs-code audit; conformance gate
reanalysis synthesize → ai_work/synthesis/{summary.json, final_report.md, hist_*.svg}
                       ai_work/outcome_registry.jsonl (append-only alias store)
```

### 2.4 Key design decisions

- **Runner seam.** `orchestrator.run_with_agents(config, workspaces, archetypes,
  runner, workers=)` takes any `runner(workspace, spec)`. Production uses
  `opencode_runner.run_opencode`; tests inject stubs.
- **Shared service by default.** `--standalone` (per-run private server, ~600 MB
  each) is opt-in; the shared service uses ~40% less RAM at the same concurrency
  (measured). Neither affects run independence.
- **Non-zero analyst temperature.** `llm.temperature` (default `0.7`) → a
  run-scoped `opencode.json` sets `providers.<p>.body.temperature`. OpenCode V2
  ignores per-agent temperature, so it must be set at provider/model level.
- **Plan is authoritative.** `TASK.md`/prompt state that explicit plan language
  must be followed and ambiguity is the analyst's choice; the spec is advisory.
  `conformance.py` rejects a run only when the code contradicts an **explicit**
  plan requirement.
- **No point estimates in grouping.** Outcome labels are canonicalized purely
  from the analyst's text (name first, estimand description as fallback), then
  validated/unified against the spec's canonical construct + windows. Aggregation
  is **per run** (one observation per `(run, canonical key)`); duplicates are
  dropped and counted.
- **Decisions are not normalized.** Free-text `decision_notes` are preserved
  verbatim; the report counts decision **themes** by keyword search over the
  analysts' own words, so discretion is not flattened into a taxonomy.

### 2.5 Contracts

- **Results contract** (`output/results.json`, one record per estimand): `outcome`,
  `estimate`, `standard_error`, `p_value`, `n_analytic`, `confidence_interval`,
  `model_summary`, `estimand`, `decision_notes`, optional `standardized_effect`.
- **Canonical run result** (`output/run_result.json`, runner-owned): the wrapper
  the synthesizer reads — `validation_status`, `primary_results`, timing, `llm_usage`,
  `spec_audit`, `security_issues`, `plan_conformance`, `dropped_results`.
- **Summary** (`ai_work/synthesis/summary.json`): run counts, `estimates_by_outcome`
  (runs/mean/std/median/classification/raw_estimates/run_contributions),
  `outcome_mapping`, `total_llm_usage`, `decision_audit_summary`, `run_decisions`.

---

## 3. Status (verified)

Measured on `examples/run30` (30 runs, deepseek, 6 workers, shared service):

| Metric | Value |
|---|---|
| Acceptance | 29/30 (96.7%) |
| Cost | ~$0.019/run (~$9.5 per 500) |
| Wall time | ~200 s/run (median 192, range 108–351) |
| Peak RAM (6 workers) | 3.6 GB of 7.8 GB |
| Canonical outcome groups | 16 (was 127 before canonicalization) |
| Primary 1-week | 28 runs (+1 `total_kwh`) = 29/29; σ ≈ 0.026 |

Projection: **500 runs ≈ 4.6 h / ~$9.5 at 6 workers**.
Testing: **105 tests pass**. Lint: clean on new code; ~10 pre-existing findings
remain in `synthesizer.py`/`data_inventory.py`.

The report (`final_report.md`) includes per-primary-outcome distributions with a
text histogram and an embedded SVG histogram, outlier runs, a decision-theme
frequency table with a common-vs-rare summary, the decisions behind each outlier,
and rejection reasons.

---

## 4. How to run

```bash
pip install -e .
export OPENROUTER_API_KEY=...          # used by OpenCode and spec extraction
reanalysis run-all --n-runs 30 --workers 6
```

See `README.md` for the full walkthrough.

---

## 5. Outstanding items

Priority order.

1. **Result validation: `confidence_interval` type.** One run was rejected because
   the agent emitted `confidence_interval` as a dict (`{level, lower, upper}`)
   instead of `[lower, upper]`. Coerce that shape (like the existing
   `model_summary`/`decision_notes` coercions) to reach 30/30.
2. **Run independence is not enforced.** Agents run with unrestricted shell/edit
   access and every run workspace is a sibling under `ai_work/runs/`, so a run
   *could* read another's output. Mitigations to add: run-scoped `read`/`edit`
   permission rules, and a shell-command path audit recorded per run. True
   prevention needs per-run OS sandboxing.
3. **Canonicalization edge cases.** A run whose labels say `cumulative_kwh`
   resolves to `total_kwh|*` and sits outside the average-daily primary bucket;
   construct unification can also merge a label variant that is an outlier
   (inflating one group's σ). Consider refining the construct rules or surfacing
   a merge/ambiguity flag in the summary.
4. **Dead code — DONE.** `synthesizer._classify_outcome_from_code`/`_make_canonical`
   (+ helpers), the `plan_parser.py` legacy LLM path (`parse_plan`,
   `_structure_with_llm`, `_fallback_extraction`), `workspace.py`, and
   `result_validator.validate_run_output` were removed together with their orphaned
   tests. `archetypes.py` is intentionally retained (see item 12).
5. **Lint debt.** The former `SIM102`/`B023` findings cleared with the dead-code
   removal. Two pre-existing `BLE001` (blind `except Exception`) findings remain in
   live code — `data_inventory.py` and `synthesizer._compute_cohens_d`; annotate them.
6. **Config has inert fields.** `llm.code_model`/`debug_model`/`code_max_tokens`/
   `log_prompts`/`log_dir`, `execution.*`, `researcher_simulation.archetype_sampling`/
   `force_diversity`/`blind_runs`, and `validation.*` are no longer read. Prune,
   or wire them to real behavior.
7. **Audit log.** `output/audit_log.json` is no longer written; cost/usage now
   lives in `run_result.json`. Either emit an audit log again or document the
   change and remove lingering references.
8. **Scale validation.** The 30-run batch is validated; a 500-run run has not
   been executed end to end. Confirm acceptance, cost, memory, and OpenRouter
   rate limits at scale, and record recommended worker counts.
9. **Model choice.** `deepseek-v4.1-flash` is reliable and cache-cheap. A cheaper
   `qwen3.7-flash` was ~half the price but failed the task (0/3 usable). Revisit
   only with a stronger cheaper model; re-measure acceptance, not just cost.
10. **Fixtures / repo hygiene.** `examples/nycha_attempt1` and `nycha_attempt2`
    are tracked only because tests read them. Consider moving them under
    `tests/fixtures/` so `examples/` can be ignored except `run30`.
11. **Report polish.** Optional: an outlier-count summary line in the Overview;
    dedupe a run's notes globally in the outlier section instead of per outcome.
12. **Archetypes.** Either implement researcher archetypes (inject persona into
    the prompt) or remove the module and its config fields; currently out of scope.
    (The module is intentionally kept for now.)
13. **Plan-fidelity conformance skips on reasoning models.** `conformance.py`
    hard-codes `max_tokens=1024`. A reasoning `plan_model` (e.g.
    `qwen/qwen3.6-plus`) spends the whole completion budget on reasoning and
    returns empty content, so the audit degrades to `skipped=True`
    (`"Auditor returned non-JSON output: "`) and the explicit-contradiction gate
    never actually runs. Verified end to end: the same call with `max_tokens=4096`
    returns valid JSON. Raise the cap (or make it configurable via `config.yaml`),
    then re-run a 2-run check to confirm the gate evaluates.
14. **Security: rotate the exposed GitHub PAT.** A fine-grained PAT had been
    written into `.git/config` `remote.origin.url`. It has been removed locally and
    pushes now authenticate via the Codespaces credential helper, but the value was
    surfaced in a session transcript, so it must be revoked/rotated in GitHub ->
    Settings -> Developer settings -> Personal access tokens (and the
    `GH_TOKEN`/`GITHUB_TOKEN` secret regenerated if it shares the value).
