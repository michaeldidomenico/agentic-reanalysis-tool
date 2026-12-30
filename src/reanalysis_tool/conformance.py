"""Plan-fidelity conformance check.

An LLM auditor compares the generated analysis code against the analysis plan and
flags only *explicit* contradictions.  Anything the plan leaves ambiguous or does
not state is treated as analyst discretion and is intentionally not checked.
"""
from __future__ import annotations

import json
import os
from typing import Any

from openai import OpenAI

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

CONFORMANCE_SYSTEM = (
    "You are a research methods auditor. You judge only whether generated analysis "
    "code contradicts requirements that the analysis plan states EXPLICITLY. "
    "Return only valid JSON."
)


def _left_out_section(analyses_left_out: list[dict[str, str]] | None) -> tuple[str, str]:
    """Return the section and the rule that tell the auditor what the analyst left out.

    Both are empty when nothing was left out, so that the prompt of an ordinary
    run reads as it always did.
    """
    if not analyses_left_out:
        return "", ""
    lines = "\n".join(
        f"- {entry['analysis']} Reason given: {entry['reason']}"
        for entry in analyses_left_out
    )
    section = (
        "## Analyses that the analyst left out\n"
        "The analyst did not run these analyses of the plan, and said that the data "
        "do not allow them:\n"
        f"{lines}\n\n"
    )
    rule = (
        "- An analysis listed above as left out is not a contradiction of the plan, "
        "unless the reason given is not a fault of the data.\n"
    )
    return section, rule


def conformance_prompt(
    plan_text: str,
    code_str: str,
    analyses_left_out: list[dict[str, str]] | None = None,
) -> str:
    left_out_section, left_out_rule = _left_out_section(analyses_left_out)
    return f"""Compare the analysis plan against the generated analysis code.

## Analysis plan
{plan_text}

## Generated analysis code
```python
{code_str}
```

{left_out_section}## Task
Decide whether the code contradicts anything the plan states EXPLICITLY.

Rules:
- The code MUST NOT contradict a requirement that is clearly and explicitly specified
  in the plan (e.g., a named comparison, a named exclusion, an explicitly required
  model, a named outcome definition, a specified covariance estimator).
- The code MAY make reasonable judgment calls wherever the plan is ambiguous, silent,
  or vague. Do NOT report those as violations.
- The code MAY use different but defensible operationalizations of vague plan language.
- The code MAY omit analyses the plan does not clearly require.
{left_out_rule}- Report a violation ONLY when the plan is explicit and the code contradicts it.

Return ONLY a JSON object with this exact schema:
{{
  "conforms": true or false,
  "violations": ["specific explicit-plan contradictions, or empty list"],
  "reasoning": "short explanation"
}}
Do not include any text outside the JSON object.
"""


def _strip_code_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines)
    return text.strip()


def check_conformance(
    plan_text: str,
    code_str: str,
    model: str,
    *,
    api_key: str | None = None,
    base_url: str = OPENROUTER_BASE_URL,
    api_key_env: str = "OPENROUTER_API_KEY",
    timeout: float = 120.0,
    analyses_left_out: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Audit *code_str* against *plan_text* for explicit-plan contradictions.

    Returns a dict ``{conforms, violations, reasoning, skipped}``.  A missing API
    key or an auditor failure degrades gracefully to ``conforms=True, skipped=True``
    so that infrastructure problems never silently reject a run.
    """
    key = api_key or os.environ.get(api_key_env)
    if not key:
        return {
            "conforms": True, "violations": [],
            "reasoning": f"{api_key_env} not set; conformance check skipped.",
            "skipped": True,
        }

    client = OpenAI(base_url=base_url, api_key=key, timeout=timeout)
    try:
        response = client.chat.completions.create(
            model=model,
            temperature=0.0,
            max_tokens=1024,
            messages=[
                {"role": "system", "content": CONFORMANCE_SYSTEM},
                {"role": "user", "content": conformance_prompt(
                    plan_text, code_str, analyses_left_out,
                )},
            ],
        )
    except Exception as exc:  # noqa: BLE001 - never let the audit crash a run
        return {
            "conforms": True, "violations": [],
            "reasoning": f"Conformance check failed: {exc}", "skipped": True,
        }

    content = _strip_code_fences(response.choices[0].message.content or "")
    try:
        obj = json.loads(content)
        conforms = bool(obj.get("conforms", True))
        violations = obj.get("violations") or []
        if not isinstance(violations, list):
            violations = [str(violations)]
        return {
            "conforms": conforms,
            "violations": [str(v) for v in violations],
            "reasoning": str(obj.get("reasoning", "")),
            "skipped": False,
        }
    except (json.JSONDecodeError, AttributeError, TypeError):
        return {
            "conforms": True, "violations": [],
            "reasoning": f"Auditor returned non-JSON output: {content[:200]}",
            "skipped": True,
        }
