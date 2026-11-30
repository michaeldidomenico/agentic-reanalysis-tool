"""Dry-run validation and review of LLM-generated analysis code."""
from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any

from openai import OpenAI


class DryRunResult:
    def __init__(self, approved: bool, issues: list[str], fixed_code: str | None = None) -> None:
        self.approved = approved
        self.issues = issues
        self.fixed_code = fixed_code


def validate_code(code: str, valid_columns: list[str]) -> DryRunResult:
    """Rule-based validation of generated analysis code."""
    issues: list[str] = []
    fixed_code = code

    # Security checks - dangerous patterns
    dangerous_patterns = [
        (r'\bexec\s*\(', "Use of exec() is forbidden"),
        (r'\beval\s*\(', "Use of eval() is forbidden"),
        (r'\bos\.system\s*\(', "Use of os.system() is forbidden"),
        (r'\bsubprocess\.', "Use of subprocess is forbidden"),
        (r'\bopen\s*\(', "Use of open() is forbidden"),
        (r'\bimport\s+requests\b', "Use of requests library is forbidden"),
        (r'\bimport\s+urllib\b', "Use of urllib is forbidden"),
        (r'\bimport\s+http\b', "Use of http library is forbidden"),
        (r'\bsocket\b', "Use of socket is forbidden"),
        (r'\b__import__\s*\(', "Use of __import__() is forbidden"),
    ]
    for pattern, message in dangerous_patterns:
        if re.search(pattern, code):
            issues.append(message)

    # Import whitelist
    allowed_imports = {"pandas", "numpy", "statsmodels", "scipy", "json", "math"}
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        issues.append(f"Syntax error in generated code: {exc}")
        return DryRunResult(approved=False, issues=issues, fixed_code=None)

    # Check for required output structure
    if 'json.dumps' not in code:
        issues.append("Code must print a JSON result using json.dumps()")

    required_fields = ["estimate", "standard_error", "p_value", "n_analytic", "confidence_interval"]
    for field in required_fields:
        if f'"{field}"' not in code and f"'{field}'" not in code:
            issues.append(f"Missing required output field: {field}")

    # Check for treatment variable
    if 'treatment' not in code:
        issues.append("Code must reference 'treatment' variable")

    # Check for integer positional indexing on model results (common pandas/statsmodels bug)
    integer_index_patterns = [
        r'\.params\[0\]',
        r'\.params\[1\]',
        r'\.params\[2\]',
        r'\.bse\[0\]',
        r'\.bse\[1\]',
        r'\.bse\[2\]',
        r'\.pvalues\[0\]',
        r'\.pvalues\[1\]',
        r'\.pvalues\[2\]',
        r'\.conf_int\(\)\[0\]',
        r'\.conf_int\(\)\[1\]',
    ]
    for pattern in integer_index_patterns:
        if re.search(pattern, code):
            issues.append(f"Possible integer positional indexing detected: {pattern}. Use label-based indexing by name instead.")

    # Check for data file read
    if 'pd.read_csv' not in code and 'pd.read_excel' not in code:
        issues.append("Code must read data using pandas")

    # Variable coherence check - find undefined variables
    try:
        tree = ast.parse(code)
        defined_vars = set()
        used_vars = set()
        
        for node in ast.walk(tree):
            # Track variable assignments
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        defined_vars.add(target.id)
            # Track for-loop variables
            if isinstance(node, ast.For):
                if isinstance(node.target, ast.Name):
                    defined_vars.add(node.target.id)
            # Track with-statement variables
            if isinstance(node, ast.With):
                for item in node.items:
                    if item.optional_vars and isinstance(item.optional_vars, ast.Name):
                        defined_vars.add(item.optional_vars.id)
            # Track except clause variables
            if isinstance(node, ast.ExceptHandler):
                if node.name and isinstance(node.name, str):
                    defined_vars.add(node.name)
            # Track function arguments
            if isinstance(node, ast.arguments):
                for arg in node.args:
                    if isinstance(arg, ast.Name):
                        defined_vars.add(arg.id)
            # Track function/class definitions
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                defined_vars.add(node.name)
            # Track list comprehension variables
            if isinstance(node, ast.ListComp):
                for gen in node.generators:
                    if isinstance(gen.target, ast.Name):
                        defined_vars.add(gen.target.id)
            # Track generator expression variables
            if isinstance(node, ast.GeneratorExp):
                for gen in node.generators:
                    if isinstance(gen.target, ast.Name):
                        defined_vars.add(gen.target.id)
            # Track variable references
            if isinstance(node, ast.Name):
                used_vars.add(node.id)
        
        # Variables that are used but never defined (excluding builtins and common names)
        builtins = {'print', 'len', 'range', 'str', 'int', 'float', 'list', 'dict', 'set', 'tuple',
                    'True', 'False', 'None', 'abs', 'min', 'max', 'sum', 'sorted', 'enumerate',
                    'zip', 'map', 'filter', 'isinstance', 'hasattr', 'getattr', 'setattr',
                    'json', 'math', 'pd', 'np', 'sm', 'stats', 'Exception', 'ValueError', 
                    'KeyError', 'TypeError', 'IndexError', 'AttributeError', 'RuntimeError',
                    'StopIteration', 'OSError', 'IOError', 'Warning', 'UserWarning'}
        
        undefined = used_vars - defined_vars - builtins
        # Filter out common function names and method calls
        undefined = {v for v in undefined if not v.startswith('_')}
        
        if undefined:
            issues.append(f"Possibly undefined variables: {sorted(undefined)}")
    except SyntaxError:
        pass  # Already caught above

    if issues:
        return DryRunResult(approved=False, issues=issues, fixed_code=None)

    return DryRunResult(approved=True, issues=[], fixed_code=code)


def llm_review(code: str, spec: dict, model: str = "openai/gpt-4o-mini") -> DryRunResult:
    """LLM-based code review."""
    api_key = __import__("os").environ.get("OPENROUTER_API_KEY")
    if not api_key:
        return DryRunResult(approved=False, issues=["OPENROUTER_API_KEY not set for LLM review"], fixed_code=None)

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )

    prompt = f"""Review this analysis code for execution-blocking issues only.

## Generated Code
```python
{code}
```

## Task
Check ONLY for issues that will cause the code to crash or produce wrong estimates:
1. NameError, KeyError, TypeError, AttributeError, IndexError
2. Logic errors that invert or nullify the treatment effect
3. Security issues: file writes, network calls, subprocess spawning
4. Missing imports for modules that are used

DO NOT reject for:
- Style issues, warnings, missing docstrings
- Hardcoded file paths
- Missing error handling
- Deprecation warnings
- Performance issues

If the code will execute without crashing, respond with: APPROVED
If the code has blocking issues, respond with: REJECTED\\n<issue1>\\n<issue2>...

Respond ONLY with one of these two formats."""

    try:
        response = client.chat.completions.create(
            model=model,
            temperature=0.0,
            max_tokens=2048,
            messages=[
                {"role": "system", "content": "You are a code reviewer. Only flag execution-blocking bugs."},
                {"role": "user", "content": prompt},
            ],
        )
        content = response.choices[0].message.content or ""

        if content.startswith("APPROVED"):
            return DryRunResult(approved=True, issues=[], fixed_code=code)
        elif content.startswith("REJECTED"):
            issues = content.strip().split('\n')[1:]
            return DryRunResult(approved=False, issues=issues, fixed_code=None)
        else:
            # Default to approved if format is unclear
            return DryRunResult(approved=True, issues=[], fixed_code=code)
    except Exception as exc:
        return DryRunResult(approved=False, issues=[f"LLM review failed: {exc}"], fixed_code=None)


def dry_run_validate(
    code: str,
    valid_columns: list[str],
    use_llm_review: bool = False,
    review_model: str = "openai/gpt-4o-mini",
) -> tuple[DryRunResult, str]:
    """Run dry-run validation on generated code.
    
    Returns (result, final_code).
    """
    # Step 1: Rule-based validation (lenient - only security and structure)
    rule_result = validate_code(code, valid_columns)
    if not rule_result.approved:
        return rule_result, code

    # Step 2: LLM review (optional)
    if use_llm_review:
        llm_result = llm_review(code, {}, model=review_model)
        if llm_result.fixed_code:
            # Re-validate fixed code
            revalidate = validate_code(llm_result.fixed_code, valid_columns)
            if revalidate.approved:
                return revalidate, llm_result.fixed_code
            return revalidate, llm_result.fixed_code
        if not llm_result.approved:
            return llm_result, code

    return rule_result, code
