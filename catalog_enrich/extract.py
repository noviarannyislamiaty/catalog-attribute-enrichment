"""Rule-based attribute extraction (regex + gazetteer) and supplier-column parsing."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from . import units as U
from .gazetteer import APPAREL_SIZES, BED_SIZES, COLOR_CODES, COLORS, MATERIALS
from .schema import applicable_attributes


def _surface_index(vocab: dict[str, list[str]]) -> list[tuple[re.Pattern, str]]:
    pairs = [(s, canon) for canon, forms in vocab.items() for s in forms]
    pairs.sort(key=lambda p: -len(p[0]))  # longest surface form wins ("navy blue" before "blue")
    return [(re.compile(r"(?<![\w-])" + re.escape(s) + r"(?![\w-])", re.I), canon) for s, canon in pairs]


_COLOR_IDX = _surface_index({k: [f for f in v if f not in COLOR_CODES] for k, v in COLORS.items()})
_COLOR_CODE_IDX = _surface_index(COLORS)
_MATERIAL_IDX = _surface_index(MATERIALS)


def _first_vocab(text: str, index) -> str | None:
    best = None
    for pat, canon in index:
        m = pat.search(text or "")
        if m and (best is None or m.start() < best[0]):
            best = (m.start(), canon)
    return best[1] if best else None


def extract_color(text: str, allow_codes: bool = False) -> str | None:
    return _first_vocab(text, _COLOR_CODE_IDX if allow_codes else _COLOR_IDX)


def extract_material(text: str) -> str | None:
    return _first_vocab(text, _MATERIAL_IDX)


_APPAREL_WORD = {f: k for k, forms in APPAREL_SIZES.items() for f in forms if len(f) > 3}
_APPAREL_RE = re.compile(r"\bsize[:\s]+(XXL|2XL|XL|L|M|S)\b|\((XXL|2XL|XL|L|M|S)\)|\b(2XL|XXL|XL)\b|\b("
                         + "|".join(sorted(map(re.escape, _APPAREL_WORD), key=len, reverse=True))
                         + r")\b", re.I)
_SHOE_RE = re.compile(r"\bEU\s?(3[5-9]|4[0-9])\b|\bsize\s(3[5-9]|4[0-9])(?:\sEU)?\b|\bUS\s?(\d{1,2})\b", re.I)
_BED_RE = re.compile(r"\b(" + "|".join(BED_SIZES) + r")\b(?:\s+size)?", re.I)
_PACK_RES = [re.compile(p, re.I) for p in (
    r"\bpack of (\d+)\b", r"\b(\d+)\s?-?\s?pack\b", r"\bset of (\d+)\b", r"\b(\d+)\s?(?:pcs|pieces|count|ct)\b")]


def extract_size(text: str, leaf: str | None) -> str | None:
    t = text or ""
    if leaf and "Footwear" in leaf:
        m = _SHOE_RE.search(t)
        if not m:
            return None
        if m.group(3):
            try:
                return f"EU {U.eu_from_us_shoe(float(m.group(3)))}"
            except U.UnitError:
                return None
        return f"EU {m.group(1) or m.group(2)}"
    if leaf and "Bedding" in leaf:
        m = _BED_RE.search(t)
        return m.group(1).capitalize() if m else None
    m = _APPAREL_RE.search(t)
    if not m:
        return None
    raw = (m.group(1) or m.group(2) or m.group(3) or m.group(4)).lower()
    if raw == "2xl":
        return "XXL"
    return _APPAREL_WORD.get(raw, raw.upper())


def extract_pack(text: str) -> int | None:
    t = text or ""
    if re.search(r"\bsingle\b", t, re.I):
        return 1
    hits = [(m.start(), int(m.group(1))) for p in _PACK_RES for m in p.finditer(t)]
    return min(hits)[1] if hits else None


def extract_dimensions(text: str, leaf: str | None) -> tuple | None:
    d = U.parse_dimensions(text)
    if d:
        return d
    if leaf and "Frying Pans" in leaf:  # pans are sold by diameter only
        v = U.parse_length(text)
        return (round(v, 1),) if v else None
    return None


EXTRACTORS = {
    "color": lambda t, leaf: extract_color(t),
    "material": lambda t, leaf: extract_material(t),
    "size": extract_size,
    "capacity_gb": lambda t, leaf: U.parse_storage(t),
    "volume_ml": lambda t, leaf: U.parse_volume(t),
    "wattage_w": lambda t, leaf: U.parse_power(t),
    "weight_kg": lambda t, leaf: U.parse_mass(t),
    "pack_count": lambda t, leaf: extract_pack(t),
    "dimensions_cm": extract_dimensions,
}


ACCESSORY_RE = re.compile(r"\b(bonus|adapter|charger|to-go|travel cup|included accessory|compatible with)\b", re.I)


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text or "") if s]


def description_views(description: str) -> list[str]:
    """Search order for the description: labelled 'Key: value.' sentences first, then the
    remaining sentences; sentences about accessories (bonus cup, charger...) are skipped."""
    sents = [s for s in _sentences(description) if not ACCESSORY_RE.search(s)]
    labelled = [s for s in sents if re.match(r"^[A-Z][a-z]+:\s", s)]
    return [" ".join(labelled), " ".join(s for s in sents if s not in labelled)]


@dataclass
class Extraction:
    values: dict = field(default_factory=dict)
    source: dict = field(default_factory=dict)  # attr -> "title" | "description"


def extract_text(title: str, description: str, leaf: str | None) -> Extraction:
    """Extract every attribute applicable to `leaf` (title wins over description)."""
    attrs = applicable_attributes(leaf) if leaf else list(EXTRACTORS)
    out = Extraction()
    for a in attrs:
        title_view = "" if ACCESSORY_RE.search(title or "") else (title or "")
        views = [("title", title_view)] + [("description", v) for v in description_views(description)]
        for src, txt in views:
            v = EXTRACTORS[a](txt or "", leaf)
            if v is not None:
                out.values[a], out.source[a] = v, src
                break
    return out


_CANON_UNIT = {"capacity_gb": " GB", "volume_ml": " ml", "wattage_w": " W", "weight_kg": " kg"}


def parse_column(attr: str, raw, leaf: str | None):
    """Parse a structured supplier attribute cell. Bare numbers get the canonical unit."""
    if raw is None or (isinstance(raw, float) and raw != raw):
        return None
    s = str(raw).strip()
    if not s:
        return None
    if attr == "color":
        return extract_color(s, allow_codes=True)
    if attr == "material":
        return extract_material(s)
    if attr == "size":
        return extract_size(s if " " in s or len(s) > 3 else f"size {s}", leaf) or extract_size(s, leaf)
    if attr == "pack_count":
        if s.isdigit():
            return int(s)
        return extract_pack(s)
    if attr == "dimensions_cm":
        return extract_dimensions(s if re.search(r"[a-z\"]", s, re.I) else s + " cm", leaf)
    if re.fullmatch(r"\d+(?:[.,]\d+)?", s):
        x = float(s.replace(",", "."))
        # plausibility: bare "1.5" for a kettle is litres, bare "2" for a drive is TB
        if attr == "volume_ml" and x < 10:
            return round(x * 1000, 1)
        if attr == "capacity_gb" and x < 16:
            return x * 1000
        s += _CANON_UNIT[attr]
    return EXTRACTORS[attr](s, leaf)
