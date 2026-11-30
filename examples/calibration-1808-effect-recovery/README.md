# Calibration Experiment: 1808 Energy Use Feedback

## Purpose

This experiment tests whether the reanalysis tool can recover known effect sizes from synthetic data generated from the 1808 analysis plan (`examples/demo_project/input/analysis_plan/1808-energy-use-feedback.pdf`).

The reanalysis tool is **blind** to the dataset creation process and must infer analysis specifications, handle missing data, and produce estimates entirely from the plan, data inventory, and raw data.

## Known Effect Sizes

The synthetic dataset (`input/raw_data/hud_energy_calibration.csv`) was created by manipulating the outcome variables from the original `hud_energy.csv`:

| Outcome | True Effect | How Applied |
|---------|-------------|-------------|
| `week1_kwh` (1-week average daily energy use) | **-2.5%** | Treatment-group `week1_kwh` multiplied by exact scaling factor so the complete-case treatment mean is -2.5% below the control mean |
| `week8_kwh` (8-week average daily energy use) | **-5.0%** | Treatment-group `week8_kwh` multiplied by exact scaling factor so the complete-case treatment mean is -5.0% below the control mean |

These effects are applied **proportionally** to every non-missing treatment observation, preserving the original covariance structure.

## Data Construction Details

### Source
- Original data: `examples/demo_project/input/raw_data/hud_energy.csv`
- N = 4,723 units; balanced treatment (2,360 treatment, 2,363 control)

### Manipulation Steps
1. **Outliers added first**: 3 extreme high values per arm per outcome (~3.5 SD above arm mean). Added before effect scaling so the proportional relationship is preserved.
2. **Exact effect scaling**: Computed the exact multiplier needed so the final complete-case means achieve the target -2.5% and -5% reductions.
3. **Extra covariates** (ambiguous, not in primary plan):
   - `household_income_bracket` (1–5, correlated with baseline energy)
   - `primary_language` (English/Spanish/Other, correlated with development)
   - `child_under_10` (binary, correlated with bedroom size)
4. **Alternative outcomes**:
   - `week1_kwh_per_sqft`
   - `week8_kwh_per_sqft`
5. **Missing baseline indicator** (`missing_baseline`, `imputed_baseline`): ~7% of units have missing `baseline_kwh`. This is explicitly required by the plan.
6. **Additional outcome missingness**: ~4% of originally valid week-1 and week-8 records were set to missing. This creates researcher discretion around complete-case vs. available-case analysis.

## Pipeline Architecture: Independent Per-Run Processing

### Design Choice
Each of the 500 runs is **fully independent**. For every run, the tool:
1. **Independently parses the analysis plan PDF** into its own `plan_contract.json` and `plan_evidence.yaml`
2. **Independently generates its own data inventory** (`data_inventory.json`) from the raw data
3. **Generates an analysis spec** using the per-run plan and inventory, influenced by its assigned researcher archetype
4. **Executes the analysis** and writes results

### Rationale
The initial implementation shared a single `plan_contract.json` and `data_inventory.json` across all runs. While this is efficient, it assumes the plan's structure is unambiguous and that all researcher variability enters at the spec-generation stage.

In reality, different analysts may **extract different decisions** from the same analysis plan:
- They may identify different planned analyses or exclusion criteria
- They may interpret the primary outcome variable differently
- They may disagree about which covariates are required vs. discretionary

By making each run fully independent, we capture this **upstream noise** in addition to the downstream noise from spec generation and execution. This better simulates a population of independent researchers starting from the same raw inputs.

### Tradeoffs
- **Cost**: Each run makes 2 LLM calls (plan parse + spec generation) instead of 1. For 500 runs, this adds ~$0.0035 in LLM costs (negligible).
- **Time**: Adds ~5–10 minutes of additional wall time for 500 runs.
- **Storage**: Each run workspace stores its own `plan_contract.json`, `plan_evidence.yaml`, and `data_inventory.json` (~a few KB each). With symlinked raw data, total disk usage remains low.

## Expected Researcher Degrees of Freedom

| Decision Point | Options Present in Data | Plan Guidance |
|----------------|------------------------|---------------|
| Missing data strategy | Complete-case vs. available-case | Exclude units with >75% missing outcome data; primary analysis uses complete cases |
| Outcome variable | `week1_kwh`, `week1_kwh_per_sqft`, etc. | Primary outcomes are raw average daily kWh |
| Covariate adjustment | Baseline energy, income, language, child indicator | Plan requires baseline + missing-baseline indicator; other covariates are discretionary |
| Outlier handling | Keep all vs. winsorize/trim | Plan says examine distribution blind to treatment; executor currently keeps all |
| Standard errors | Classical vs. robust (HC2) | Plan specifies HC2 |
| Model specification | Difference-in-means vs. OLS | Plan specifies a regression with block fixed effects |

## How to Run

```bash
# Validation run (3 runs)
reanalysis run-all config.yaml

# Full calibration run (500 runs, 8 workers)
reanalysis run-all --workers 8 config.yaml
```

## Artifacts

### Global artifacts (reference)
- `ai_work/plan_contract.json` — parsed analysis plan (reference)
- `ai_work/data_inventory.json` — data inventory (reference)
- `ai_work/plan_evidence.yaml` — parsed plan evidence (reference)

### Per-run artifacts
- `ai_work/runs/run_XXXX/plan_contract.json` — independently parsed plan for this run
- `ai_work/runs/run_XXXX/plan_evidence.yaml` — independently parsed plan evidence for this run
- `ai_work/runs/run_XXXX/input/data_inventory.json` — independently generated data inventory for this run
- `ai_work/runs/run_XXXX/work/analysis_spec.json` — generated analysis spec
- `ai_work/runs/run_XXXX/output/results.json` — execution results
- `ai_work/runs/run_XXXX/output/audit_log.json` — run audit log

### Synthesis artifacts
- `ai_work/synthesis/summary.json` — aggregated estimates and statistics
- `ai_work/synthesis/final_report.md` — human-readable synthesis report

## Calibration Criterion

The experiment succeeds if the distribution of accepted estimates centers on:
- **Week 1**: approximately **-0.48 kWh** (-2.5%)
- **Week 8**: approximately **-0.83 kWh** (-5.0%)

Large deviations, systematic bias, or high rejection rates indicate the tool is not recovering the known effect.


## Outstanding Issues (as of latest test)

### 1. Variable coherence false positives
The AST-based undefined-variable check still flags exception class names like `Exception`, `ValueError` when they appear in `except` blocks. We added them to the builtins exclusion list, but the check runs before the except handler binding in some cases. **Fix:** expand the builtins set or scope the check to function/loop bodies only.

### 2. Rank-deficient matrix crashes
`model.summary().as_text()` crashes on singular matrices even though the estimates are valid. We added a patcher that injects `_safe_summary()` and replaces the call, but it only triggers when `model.summary()` appears literally. Some LLM outputs use `results.summary().as_text()` or assign to a variable first. **Fix:** broaden the patcher to catch `summary().as_text()` on any fitted-model variable.

### 3. LLM variable name mismatches
The generated code sometimes references variables that aren't defined in the current scope (e.g., `y_model` when only `y` exists). The validator catches these, but they still cause execution failures. **Fix:** strengthen the prompt's self-review instruction and/or add a pre-execution AST scope check.

### 4. Sanitizer regex FutureWarning
`re.sub(r'\[[^\]]*\]', '', text)` triggers a FutureWarning in Python 3.14 about nested sets. **Fix:** rewrite as `re.sub(r'\[[^\[\]]*\]', '', text)`.

### 5. Test coverage
We have only validated on 3 runs with 3 workers. Need to verify behavior at 500-run scale, especially:
- Dry-run validation overhead
- LLM reviewer API call volume
- Cost accumulation
