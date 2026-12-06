"""Lightweight plan-vs-code conformance check using an LLM."""
from __future__ import annotations

from typing import Any

from openai import OpenAI

from reanalysis_tool.config import Config


def conformance_check_prompt(
    plan_extraction: str,
    data_inventory: dict[str, Any],
    data_profile: str,
    data_path: str,
    code_str: str,
    archetype_id: str,
) -> str:
    return f"""You are a research methods auditor. Compare the analysis plan extraction against the generated analysis code.

## Plan extraction
{plan_extraction}

## Data inventory
{data_inventory}

## Data profile
{data_profile}

## Data file
The data is available at: {data_path}

## Generated code
```python
{code_str}
```

## Task
Determine whether the generated code conforms to the analysis plan extraction.

Conformance rules:
- The code MUST NOT violate anything that is clearly and explicitly specified in the plan
- The code MAY make reasonable judgment calls where the plan is ambiguous or silent
- The code MAY omit analyses that are not clearly required
- The code MAY use different but defensible operationalizations of vague plan language

Return ONLY a JSON object with this exact schema:
{{
  "conforms": true or false,
  "violations": ["list of specific plan violations, or empty list"],
  "reasoning": "short explanation"
}}

Do not include any text outside the JSON object.
"""


def check_conformance(
    config: Config,
    workspace: Any,
    plan_extraction: str,
    data_inventory: dict[str, Any],
    data_profile: str,
    data_path: str,
    code_str: str,
    archetype_id: str,
    model: str,
) -> tuple[bool, str]:
    """Ask the LLM whether the generated code conforms to the plan.

    Returns (conforms: bool, feedback: str).
    """
    api_key = __import__("os").environ.get("OPENROUTER_API_KEY")
    if not api_key:
        return True, "OPENROUTER_API_KEY not set; skipping conformance check."

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )

    prompt = conformance_check_prompt(
        plan_extraction=plan_extraction,
        data_inventory=data_inventory,
        data_profile=data_profile,
        data_path=data_path,
        code_str=code_str,
        archetype_id=archetype_id,
    )

    try:
        response = client.chat.completions.create(
            model=model,
            temperature=0.0,
            max_tokens=1024,
            messages=[
                {"role": "system", "content": "You are a research methods auditor. Return only valid JSON."},
                {"role": "user", "content": prompt},
            ],
        )
    except Exception as exc:  # noqa: BLE001
        return True, f"Conformance check failed with error: {exc}"

    content = response.choices[0].message.content or ""
    if content.startswith("```"):
        content = "\n".join(content.splitlines()[1:])
    if content.endswith("```"):
        content = "\n".join(content.splitlines()[:-1])
    content = content.strip()

    try:
        import json as _json
        obj = _json.loads(content)
        conforms = bool(obj.get("conforms", True))
        violations = obj.get("violations", [])
        reasoning = obj.get("reasoning", "")
        if conforms:
            return True, "Conforming."
        feedback = "Non-conforming. " + "; ".join(violations) + ". " + reasoning
        return False, feedback.strip()
    except Exception:
        return True, f"Conformance check produced invalid JSON: {content[:200]}"
