# debug_outcome_names_v1 — Option 2A test output

10-run / 10-worker synthesis of the demo project using the AST-based
outcome classifier (`_classify_outcome_from_code` in synthesizer.py).

## What changed
The synthesizer no longer groups by the free-form `outcome` string that each
run's LLM invents. Instead it parses `generated_code.py` to derive a canonical
key `<source_column>|<transformation>` (e.g. `week1_kwh|none`,
`week1_kwh|divide_by_7`). This collapses substantively identical outcomes
under different names into coherent groups.

## Result
3 canonical groups from 10 runs (8 accepted, 2 rejected for execution errors):
- `week1_kwh|none` — 7 runs, mean ≈ 14.63
- `week8_kwh|none` — 7 runs, mean ≈ 9.98
- `Unknown` — 2 runs (failed_execution, no code to classify)

Compare with the pre-fix behavior where 6 distinct outcome-name groups were
produced for the same underlying constructs.

## Representative runs
- `run_0001`: direct column use, `week1_kwh|none`
- `run_0005`: `df['avg_daily_week1'] = df['week1_kwh'] / 7.0` → `week1_kwh|divide_by_7`
- `run_0007`: reused `avg_daily_energy` for week1 and week8 subsets, correctly split
- `run_0010`: `compute_avg_daily_energy` function call, correctly classified
