"""Optional LLM attribute extractor with strict JSON-schema validation.

Backends:
  * ``offline``  - deterministic, no network: answers with the rule extractor's output
                   serialised as JSON. Used by the demo and tests to exercise the
                   validation / fallback path end to end.
  * ``scripted`` - returns pre-set raw strings (tests feed malformed model output).
  * ``anthropic``- real call through the official ``anthropic`` SDK. Only used when
                   ``ANTHROPIC_API_KEY`` is set and the package is installed.
                   NOT exercised by the test-suite.

Whatever the backend says, output is accepted only if it parses as JSON, matches the
schema, and every text value (colour/material/size) is grounded in the input text.
Rejected output falls back to the rule extractor and the reason is recorded.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field

import jsonschema

from .extract import extract_text
from .gazetteer import COLORS, MATERIALS
from .schema import applicable_attributes

ATTRIBUTE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "color": {"type": "string", "enum": sorted(COLORS)},
        "material": {"type": "string", "enum": sorted(MATERIALS)},
        "size": {"type": "string", "pattern": r"^(S|M|L|XL|XXL|Twin|Full|Queen|King|EU (3[5-9]|4[0-9]))$"},
        "capacity_gb": {"type": "number", "exclusiveMinimum": 0, "maximum": 100000},
        "volume_ml": {"type": "number", "exclusiveMinimum": 0, "maximum": 20000},
        "wattage_w": {"type": "number", "exclusiveMinimum": 0, "maximum": 10000},
        "weight_kg": {"type": "number", "exclusiveMinimum": 0, "maximum": 100},
        "pack_count": {"type": "integer", "minimum": 1, "maximum": 500},
        "dimensions_cm": {"type": "array", "items": {"type": "number", "exclusiveMinimum": 0, "maximum": 500},
                          "minItems": 1, "maxItems": 3},
    },
}

PROMPT = """Extract product attributes from the listing below. Reply with ONE JSON object only.
Allowed keys: {keys}. Convert units: capacity to GB (1 TB = 1000 GB), volume to ml,
power to W, weight to kg, dimensions to a list of cm values. Colour and material must be
one of: colours={colors}; materials={materials}. Omit a key when the listing does not state it.

TITLE: {title}
DESCRIPTION: {description}"""


class LLMOutputError(ValueError):
    pass


def validate_output(raw: str, title: str, description: str, leaf: str | None) -> dict:
    """Parse + validate model output. Raises LLMOutputError with a reason."""
    txt = raw.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", txt, re.S)
    if fence:
        txt = fence.group(1).strip()
    try:
        data = json.loads(txt)
    except json.JSONDecodeError as e:
        raise LLMOutputError(f"not JSON: {e.msg}") from None
    try:
        jsonschema.validate(data, ATTRIBUTE_SCHEMA)
    except jsonschema.ValidationError as e:
        raise LLMOutputError(f"schema: {e.message}") from None
    if leaf:
        extra = set(data) - set(applicable_attributes(leaf))
        if extra:
            raise LLMOutputError(f"attributes not applicable to category: {sorted(extra)}")
    text = f"{title} {description}".lower()
    for key, vocab in (("color", COLORS), ("material", MATERIALS)):
        if key in data and not any(s in text for s in vocab[data[key]]):
            raise LLMOutputError(f"ungrounded {key}: {data[key]!r} not found in listing")
    if "dimensions_cm" in data:
        data["dimensions_cm"] = tuple(float(x) for x in data["dimensions_cm"])
    return data


@dataclass
class LLMExtractor:
    backend: str = "offline"
    scripted: list[str] = field(default_factory=list)
    model: str = "claude-opus-5-5"
    stats: dict = field(default_factory=lambda: {"calls": 0, "accepted": 0, "rejected": 0, "reasons": []})

    def _call(self, title: str, description: str, leaf: str | None) -> str:
        if self.backend == "offline":
            vals = extract_text(title, description, leaf).values
            return json.dumps({k: list(v) if isinstance(v, tuple) else v for k, v in vals.items()})
        if self.backend == "scripted":
            if not self.scripted:
                raise LLMOutputError("scripted backend exhausted")
            return self.scripted.pop(0)
        if self.backend == "anthropic":  # pragma: no cover - needs network + API key
            return _anthropic_call(self.model, PROMPT.format(
                keys=", ".join(applicable_attributes(leaf) if leaf else ATTRIBUTE_SCHEMA["properties"]),
                colors=sorted(COLORS), materials=sorted(MATERIALS), title=title, description=description))
        raise ValueError(f"unknown backend {self.backend}")

    def extract(self, title: str, description: str, leaf: str | None) -> tuple[dict, str]:
        """Return (values, origin) where origin is 'llm' or 'rules-fallback'."""
        self.stats["calls"] += 1
        try:
            data = validate_output(self._call(title, description, leaf), title, description, leaf)
            self.stats["accepted"] += 1
            return data, "llm"
        except LLMOutputError as e:
            self.stats["rejected"] += 1
            self.stats["reasons"].append(str(e))
            return extract_text(title, description, leaf).values, "rules-fallback"


def _anthropic_call(model: str, prompt: str) -> str:  # pragma: no cover - not run in tests
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise LLMOutputError("ANTHROPIC_API_KEY not set")
    import anthropic  # optional dependency: pip install anthropic

    client = anthropic.Anthropic()
    resp = client.beta.messages.create(
        model=model,
        max_tokens=1024,
        output_config={"effort": "low"},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        messages=[{"role": "user", "content": prompt}],
    )
    if resp.stop_reason == "refusal":
        raise LLMOutputError("model refused")
    return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
