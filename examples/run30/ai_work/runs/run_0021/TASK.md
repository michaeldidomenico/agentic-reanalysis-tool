# Per-Run Analysis Task

You are executing ONE independent analysis of the same dataset and plan.
Multiple runs like yours exist in parallel -- each may make different choices.

## Workspace
Work ONLY inside this workspace directory. Do NOT explore the surrounding
repository, its source code, or other runs. Do NOT ask questions or request
clarification -- make the best defensible choice and proceed.

## Authority: the plan
The analysis plan is the source of truth.
- Anything the plan states **explicitly** MUST be followed exactly.
- Anything the plan leaves **ambiguous, silent, or vague** is YOUR decision. Make a
  defensible choice and document it in `work/DECISIONS.md` and `decision_notes`.
  Do NOT treat the plan's silence as a requirement.

## Your Inputs
- `plan_text.md` -- the full analysis plan, extracted verbatim.
- `work/compact_schema.json` -- deterministic column metadata for all raw data
  files (names, dtypes, missing rates, sample values). Use these to verify your
  code references real columns.
- `work/analysis_spec.json` -- **optional, advisory**. If present it is ONE
  defensible reading of the plan produced by a deterministic extractor. It is
  useful context, but it is NOT binding: follow the plan's explicit requirements,
  and where the extractor's spec is a default or an inference (rather than explicit
  plan language), you may choose differently. If it is absent, work from
  `plan_text.md` directly.
- `input/raw_data/` -- raw data files (CSV, Parquet, Excel).

## What You Must Produce
- `output/results.json` -- JSON array of result objects, one per estimand.
  Every object must contain:
    outcome, estimate, standard_error, p_value, n_analytic, confidence_interval,
    model_summary, estimand, decision_notes
- `output/generated_code.py` -- your final executed analysis script.
- `work/DECISIONS.md` -- document every methodological choice not specified in
  the analysis plan (missing data handling, covariate selection, SE type, etc.).

## Execution Rules
1. Read the plan (and the spec, if present). Every outcome_column, covariate, and
   fixed effect MUST appear in your code with that EXACT name. Do NOT invent columns.
2. Load data from `input/raw_data/`. Check actual column names match the plan/spec.
3. Apply any exclusion rules BEFORE fitting models.
4. Create derived outcome variables as described in the plan/spec transformations.
5. Fit models using statsmodels (smf.ols or smf.logit) with the requested
   variance estimator.
6. Write results to `output/results.json` as a valid JSON array.
7. If you get errors, diagnose them from the actual traceback and fix the issue.
8. Common pitfalls:
   - After exclusions, some categorical columns may collapse to 1 level -> drop
     them from the formula or relax the filter.
   - Outcome variables are often DERIVED (not raw columns) -> compute them first.
   - Treatment must have BOTH levels (0 and 1) remaining after filtering.
