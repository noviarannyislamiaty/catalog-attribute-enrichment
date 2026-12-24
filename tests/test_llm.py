import json

import pytest

from catalog_enrich.llm import LLMExtractor, LLMOutputError, validate_output

TEE = "Apparel > Tops > T-Shirts"
TITLE, DESC = "Quillon Navy Cotton Tee Size M", "Machine washable."


def test_valid_output_accepted():
    d = validate_output('{"color": "navy", "material": "cotton", "size": "M"}', TITLE, DESC, TEE)
    assert d == {"color": "navy", "material": "cotton", "size": "M"}


def test_fenced_json_accepted():
    assert validate_output('```json\n{"size": "M"}\n```', TITLE, DESC, TEE) == {"size": "M"}


@pytest.mark.parametrize("raw,reason", [
    ("Sure! The colour is navy.", "not JSON"),
    ('{"color": "navy", "brand_story": "x"}', "schema"),
    ('{"pack_count": "three"}', "schema"),
    ('{"pack_count": 0}', "schema"),
    ('{"color": "turquoise"}', "schema"),
    ('{"size": "Medium-ish"}', "schema"),
    ('{"wattage_w": 1200}', "not applicable"),
    ('{"color": "red"}', "ungrounded"),
])
def test_bad_outputs_rejected(raw, reason):
    with pytest.raises(LLMOutputError, match=reason):
        validate_output(raw, TITLE, DESC, TEE)


def test_rejected_output_falls_back_to_rules():
    llm = LLMExtractor(backend="scripted", scripted=['{"color": "red"}', '{"color": "navy", "size": "M"}'])
    vals, origin = llm.extract(TITLE, DESC, TEE)
    assert origin == "rules-fallback" and vals["color"] == "navy"
    vals2, origin2 = llm.extract(TITLE, DESC, TEE)
    assert origin2 == "llm"
    assert llm.stats["rejected"] == 1 and llm.stats["accepted"] == 1
    assert "ungrounded" in llm.stats["reasons"][0]


def test_offline_backend_is_deterministic_and_valid():
    a = LLMExtractor().extract(TITLE, DESC, TEE)
    b = LLMExtractor().extract(TITLE, DESC, TEE)
    assert a == b and a[1] == "llm"


def test_dimensions_returned_as_tuple():
    d = validate_output(json.dumps({"dimensions_cm": [21, 14.8]}), "Notebook 21 x 14.8 cm", "", "Office > Paper > Notebooks")
    assert d["dimensions_cm"] == (21.0, 14.8)


def test_real_backend_requires_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    llm = LLMExtractor(backend="anthropic")
    vals, origin = llm.extract(TITLE, DESC, TEE)  # no network call: key check fails first
    assert origin == "rules-fallback" and "ANTHROPIC_API_KEY" in llm.stats["reasons"][0]
