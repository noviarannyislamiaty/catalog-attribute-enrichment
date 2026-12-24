"""Unit parsing and normalisation.

Canonical units: length -> cm, volume -> ml, mass -> kg, storage -> GB
(decimal, 1 TB = 1000 GB as printed on retail packaging), power -> W.
"""
from __future__ import annotations

import re

NUM = r"(\d+(?:[.,]\d+)?)"

LENGTH_TO_CM = {"mm": 0.1, "cm": 1.0, "m": 100.0, "in": 2.54, "inch": 2.54,
                "inches": 2.54, '"': 2.54, "''": 2.54}
VOLUME_TO_ML = {"ml": 1.0, "l": 1000.0, "litre": 1000.0, "liter": 1000.0,
                "litres": 1000.0, "liters": 1000.0, "fl oz": 29.5735,
                "floz": 29.5735, "fl. oz": 29.5735}
MASS_TO_KG = {"g": 0.001, "kg": 1.0, "lb": 0.45359237, "lbs": 0.45359237,
              "oz": 0.0283495}
STORAGE_TO_GB = {"mb": 0.001, "gb": 1.0, "tb": 1000.0}
POWER_TO_W = {"w": 1.0, "watt": 1.0, "watts": 1.0, "kw": 1000.0}

# US men's -> EU shoe size (fixed lookup used by the marketplace)
US_TO_EU_SHOE = {6: 39, 7: 40, 8: 41, 9: 42, 10: 43, 11: 44, 12: 45}


class UnitError(ValueError):
    pass


def _num(s: str) -> float:
    return float(s.replace(",", "."))


def convert(value: float, unit: str, table: dict[str, float]) -> float:
    key = unit.strip().lower()
    if key not in table:
        raise UnitError(f"unknown unit {unit!r}")
    return value * table[key]


def to_cm(value: float, unit: str) -> float:
    return convert(value, unit, LENGTH_TO_CM)


def to_ml(value: float, unit: str) -> float:
    return convert(value, unit, VOLUME_TO_ML)


def to_kg(value: float, unit: str) -> float:
    return convert(value, unit, MASS_TO_KG)


def to_gb(value: float, unit: str) -> float:
    return convert(value, unit, STORAGE_TO_GB)


def to_w(value: float, unit: str) -> float:
    return convert(value, unit, POWER_TO_W)


STORAGE_RE = re.compile(NUM + r"\s*(TB|GB|MB)\b(?!/s|\s*/\s*s)", re.I)  # skip speeds like MB/s
VOLUME_RE = re.compile(NUM + r"\s*-?\s*(fl\.?\s?oz|ml|litres?|liters?|l)\b", re.I)
POWER_RE = re.compile(NUM + r"\s*-?\s*(kw|watts?|w)\b", re.I)
MASS_RE = re.compile(NUM + r"\s*(kg|lbs?|g|oz)\b(?!\s*/)", re.I)
LENGTH_RE = re.compile(NUM + r"\s*(cm|mm|inches|inch|in\b|\"|'')", re.I)
DIM_RE = re.compile(
    NUM + r"\s*(?:cm|mm|in|\")?\s*[x×]\s*" + NUM + r"\s*(?:cm|mm|in|\")?"
    r"(?:\s*[x×]\s*" + NUM + r")?\s*(cm|mm|inches|inch|in\b|\")", re.I)


def parse_storage(text: str) -> float | None:
    m = STORAGE_RE.search(text or "")
    return round(to_gb(_num(m.group(1)), m.group(2)), 3) if m else None


def parse_volume(text: str) -> float | None:
    m = VOLUME_RE.search(text or "")
    if not m:
        return None
    unit = re.sub(r"\s|\.", "", m.group(2).lower())
    unit = "fl oz" if unit.startswith("fl") else unit
    return round(to_ml(_num(m.group(1)), unit), 1)


def parse_power(text: str) -> float | None:
    m = POWER_RE.search(text or "")
    return round(to_w(_num(m.group(1)), m.group(2)), 1) if m else None


def parse_mass(text: str) -> float | None:
    t = re.sub(r"fl\.?\s?oz", "", text or "", flags=re.I)  # never read fluid ounces as mass
    m = MASS_RE.search(t)
    return round(to_kg(_num(m.group(1)), m.group(2)), 3) if m else None


def parse_length(text: str) -> float | None:
    m = LENGTH_RE.search(text or "")
    return round(to_cm(_num(m.group(1)), m.group(2)), 2) if m else None


def parse_dimensions(text: str) -> tuple[float, ...] | None:
    m = DIM_RE.search(text or "")
    if not m:
        return None
    unit = m.group(4)
    vals = [m.group(1), m.group(2), m.group(3)]
    return tuple(round(to_cm(_num(v), unit), 1) for v in vals if v is not None)


def eu_from_us_shoe(us: float) -> int:
    key = int(round(us))
    if key not in US_TO_EU_SHOE:
        raise UnitError(f"US shoe size {us} outside lookup table")
    return US_TO_EU_SHOE[key]


def close(a, b, rel: float = 0.03) -> bool:
    """Tolerant equality for numbers and numeric tuples (unit round-trips)."""
    if a is None or b is None:
        return a is b
    if isinstance(a, (tuple, list)) or isinstance(b, (tuple, list)):
        a, b = tuple(a), tuple(b)
        return len(a) == len(b) and all(close(x, y, rel) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) <= rel * max(abs(a), abs(b), 1e-9)
    return str(a).strip().lower() == str(b).strip().lower()
