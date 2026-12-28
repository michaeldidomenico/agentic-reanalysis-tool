"""Post-hoc canonicalization of free-text outcome labels.

Different runs name the same estimand in different words ("one week average
daily kWh", "Primary (RQ1): ... Aug 22-28", "avg_daily_kwh_week_1", ...). To
aggregate estimates *across* runs we map each verbatim label to a stable
canonical key.

This is strictly a synthesis-time concern: the registry is never written into a
run workspace and never shown to an analysis agent, so it cannot bias any run's
choices. A raw label is preserved alongside its canonical key in all outputs.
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


def _prep(raw: str) -> str:
    """Lowercase and collapse separators so patterns can match uniformly."""
    text = _SEP.sub(" ", str(raw).lower())
    return re.sub(r"\s+", " ", text).strip()


# Ordered window rules: first match wins. Later, more generic rules follow.
_WINDOW_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("weeks 2 to 8", re.compile(r"weeks?\s*2\s*(?:to|through|thru)?\s*8")),
    ("weeks 1 to 4", re.compile(r"weeks?\s*1\s*(?:to|through|thru)?\s*4|first\s*4\s*weeks?|early\s*4")),
    ("weeks 5 to 8", re.compile(r"weeks?\s*5\s*(?:to|through|thru)?\s*8|last\s*4\s*weeks?|late\s*4")),
    ("baseline", re.compile(r"baseline|pre\s*(?:period|intervention)")),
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


def canonical_outcome(raw: str) -> str:
    """Return a canonical key for *raw*, or "" when it cannot be interpreted."""
    text = _prep(raw)
    window = _extract_window(text)
    construct = _extract_construct(text)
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
            raw, key = obj.get("raw"), obj.get("key")
            if isinstance(raw, str) and isinstance(key, str):
                mapping[raw] = key
    except OSError:
        return {}
    return mapping


class OutcomeRegistry:
    """Lookup + grow mapping from verbatim outcome labels to canonical keys.

    Resolution order: registry hit, then deterministic normalization (which is
    recorded as a new alias), then an identity fallback so an unrecognized label
    stays its own group rather than being merged wrongly.
    """

    def __init__(self, path: Path):
        self.path = path
        self._map = load_registry(path)
        self._pending: list[dict[str, Any]] = []
        self.stats = {"mapped": 0, "normalized": 0, "unmapped": 0}

    def resolve(self, raw: str) -> str:
        if raw in self._map:
            self.stats["mapped"] += 1
            return self._map[raw]

        key = canonical_outcome(raw)
        if key:
            self.stats["normalized"] += 1
            self._record(raw, key)
            return key

        self.stats["unmapped"] += 1
        fallback = f"unmapped|{_slug(raw)}"
        self._record(raw, fallback)
        return fallback

    def _record(self, raw: str, key: str) -> None:
        self._map[raw] = key
        self._pending.append({
            "raw": raw,
            "key": key,
            "added": datetime.now(UTC).isoformat(timespec="seconds"),
        })

    def flush(self) -> None:
        """Append new aliases atomically (single writer; append-only JSONL)."""
        if not self._pending:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = "".join(json.dumps(entry, ensure_ascii=False) + "\n" for entry in self._pending)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        self._pending.clear()

    def unmapped_labels(self) -> list[str]:
        return [raw for raw, key in self._map.items() if key.startswith("unmapped|")]
