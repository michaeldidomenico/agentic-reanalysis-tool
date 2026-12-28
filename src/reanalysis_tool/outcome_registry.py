"""Post-hoc canonicalization of free-text outcome labels.

Different runs name the same estimand in different words ("one week average
daily kWh", "Primary (RQ1): ... Aug 22-28", "avg_daily_kwh_week_1", ...). To
aggregate estimates *across* runs we map each verbatim label to a stable
canonical key.

This is strictly a synthesis-time concern: the registry is never written into a
run workspace and never shown to an analysis agent, so it cannot bias any run.

Resolution is a **plain-language pass over the analyst's text** -- the variable
name first, with the estimand description only as a fallback for a missing
window. It never inspects point estimates.
"""
from __future__ import annotations

import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REGISTRY_FILENAME = "outcome_registry.jsonl"

_SEP = re.compile(r"[_\-–—/]+")
_COMPOSITE = "\x1f"  # unit separator for composite registry ids

# Constructs that all denote "average daily energy use" when the plan's canonical
# outcome is expressed that way; unified against the spec index.
GENERIC_ENERGY_CONSTRUCTS = {"kwh", "avg", "avg_kwh", "avg_daily"}


def _prep(raw: str) -> str:
    """Lowercase and collapse separators so patterns can match uniformly."""
    text = _SEP.sub(" ", str(raw).lower())
    return re.sub(r"\s+", " ", text).strip()


# Ordered window rules: first match wins. Later, more generic rules follow.
_WINDOW_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("weeks 2 to 8", re.compile(r"weeks?\s*2\s*(?:to|through|thru)?\s*8")),
    ("weeks 1 to 4", re.compile(r"weeks?\s*1\s*(?:to|through|thru)?\s*4|first\s*4\s*weeks?|early\s*4")),
    ("weeks 5 to 8", re.compile(r"weeks?\s*5\s*(?:to|through|thru)?\s*8|last\s*4\s*weeks?|late\s*4")),
    ("week 8", re.compile(r"last\s*week\s*of\s*(?:the\s*)?eight")),
    ("day 1", re.compile(r"first\s*day|day\s*0?1(?!\d)")),
    (
        "1 week",
        re.compile(
            r"one\s*week|1\s*week|week\s*0?1(?!\d)"
            r"|aug(?:ust)?\s*22\s*2[89]"
            r"|2018\s*08\s*22.*2018\s*08\s*2[89]"
        ),
    ),
    (
        "8 week",
        re.compile(
            r"eight\s*week|8\s*week"
            r"|aug(?:ust)?\s*22.*(?:oct|october|10)\s*1[67]"
            r"|2018\s*08\s*22.*2018\s*10\s*1[67]"
        ),
    ),
]
for _n in range(2, 9):
    _WINDOW_RULES.append((f"week {_n}", re.compile(rf"week\s*0?{_n}(?!\d)")))
# "baseline" is checked last: it must not override an explicit outcome window,
# and it should only catch genuine baseline-period outcomes.
_WINDOW_RULES.append(
    ("baseline", re.compile(r"baseline|pre\s*(?:period|intervention)")),
)


def _extract_window(text: str) -> str:
    for key, pattern in _WINDOW_RULES:
        if pattern.search(text):
            return key
    return ""


def _extract_construct(text: str) -> str:
    has_kwh = any(w in text for w in ("kwh", "energy", "consumption", " use", "usage"))
    if "cumulative" in text or "total" in text:
        return "total_kwh" if has_kwh else "total"
    # A "daily" outcome is an average daily energy measure in this domain, even
    # when the label omits the word "average"/"kwh".
    if "daily" in text:
        return "avg_daily_kwh"
    if any(w in text for w in ("average", "avg", "mean")):
        return "avg_kwh" if has_kwh else "avg"
    if has_kwh:
        return "kwh"
    return ""


def canonical_outcome(label: str, context: str = "") -> str:
    """Canonicalize an outcome label (with an optional estimand description).

    Name-first: the observation window is taken from *label*; *context* is used
    only to supply a window (or construct) the name omits. Returns a key
    ``construct|window`` or "" when nothing interpretable is present.
    """
    ltext = _prep(label)
    window = _extract_window(ltext) or _extract_window(_prep(context))
    construct = _extract_construct(ltext) or _extract_construct(_prep(context))
    if not window and not construct:
        return ""
    return f"{construct or 'outcome'}|{window or 'unspecified'}"


def _slug(raw: str) -> str:
    return re.sub(r"\s+", " ", str(raw).strip().lower())[:80]


def load_registry(path: Path) -> dict[str, str]:
    """Read a JSONL alias registry (later lines win). Missing file -> empty."""
    mapping: dict[str, str] = {}
    if not path.exists():
        return mapping
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            key_id = obj.get("id") or obj.get("raw")
            key = obj.get("key")
            if isinstance(key_id, str) and isinstance(key, str):
                mapping[key_id] = key
    except OSError:
        return {}
    return mapping


class OutcomeRegistry:
    """Lookup + grow mapping from analyst text to canonical keys.

    Resolution order: registry hit, then deterministic normalization (recorded as
    a new alias), then an identity fallback so an unrecognized label stays its own
    group rather than being merged wrongly.
    """

    def __init__(self, path: Path):
        self.path = path
        self._map = load_registry(path)
        self._pending: list[dict[str, Any]] = []
        self.stats = {"mapped": 0, "normalized": 0, "unmapped": 0}

    @staticmethod
    def _key_id(outcome: str, estimand: str) -> str:
        # A name that already encodes the window is self-contained; otherwise the
        # estimand description disambiguates it (e.g. run_0003).
        if _extract_window(_prep(outcome)):
            return outcome
        return f"{outcome}{_COMPOSITE}{estimand}"

    def resolve(self, outcome: str, estimand: str = "") -> str:
        key_id = self._key_id(outcome, estimand)
        if key_id in self._map:
            self.stats["mapped"] += 1
            return self._map[key_id]

        key = canonical_outcome(outcome, estimand)
        if key:
            self.stats["normalized"] += 1
        else:
            self.stats["unmapped"] += 1
            key = f"unmapped|{_slug(outcome)}"
        self._map[key_id] = key
        self._pending.append({
            "id": key_id,
            "outcome": outcome,
            "key": key,
            "added": datetime.now(UTC).isoformat(timespec="seconds"),
        })
        return key

    def flush(self) -> None:
        """Append new aliases atomically (single writer; append-only JSONL)."""
        if not self._pending:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in self._pending)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        self._pending.clear()

    def unmapped_labels(self) -> list[str]:
        return sorted({k.split("|", 1)[1] for k in self._map.values() if k.startswith("unmapped|")})


def build_spec_index(spec: dict[str, Any]) -> dict[str, Any]:
    """Derive the plan's canonical construct + windows from an analysis spec."""
    canonical_key = canonical_outcome(spec.get("primary_outcome", ""), "")
    canonical_construct = canonical_key.split("|")[0] if canonical_key else ""
    windows: set[str] = set()
    for est in spec.get("estimands", []):
        parts = [str(est.get("outcome_column", "")), str(est.get("notes", ""))]
        parts += [str(t.get("transformation", "")) for t in est.get("transformations", [])]
        w = _extract_window(_prep(" ".join(parts)))
        if w:
            windows.add(w)
    return {"canonical_construct": canonical_construct, "plan_windows": windows}


def unify_with_spec(key: str, index: dict[str, Any] | None) -> tuple[str, str]:
    """Apply the spec index to a canonical key.

    Returns ``(unified_key, classification)`` where classification is ``"plan"``
    when the window matches a plan outcome, else ``"exploratory"``. Generic
    energy constructs are mapped onto the spec's canonical construct so label
    variants for the same estimand merge.
    """
    if "|" not in key:
        return key, "exploratory"
    construct, window = key.split("|", 1)
    classification = "exploratory"
    if index:
        if construct in GENERIC_ENERGY_CONSTRUCTS and index.get("canonical_construct"):
            construct = index["canonical_construct"]
        if window in index.get("plan_windows", set()):
            classification = "plan"
    return f"{construct}|{window}", classification
