"""Template-based standardized titles and bullet points."""
from __future__ import annotations

import re

from .gazetteer import PROMO_WORDS
from .schema import CANONICAL_NOUN

MAX_TITLE = 120
MAX_BULLET = 100
MAX_BULLETS = 5


def fmt_value(attr: str, v) -> str:
    if v is None:
        return ""
    if attr == "capacity_gb":
        return f"{v / 1000:g} TB" if v >= 1000 else f"{v:g} GB"
    if attr == "volume_ml":
        return f"{v / 1000:g} L" if v >= 1000 else f"{v:g} ml"
    if attr == "wattage_w":
        return f"{v:g} W"
    if attr == "weight_kg":
        return f"{v:g} kg"
    if attr == "pack_count":
        return f"Pack of {v}" if v > 1 else ""
    if attr == "dimensions_cm":
        return (f"{v[0]:g} cm" if len(v) == 1 else " x ".join(f"{x:g}" for x in v) + " cm")
    if attr in ("color", "material"):
        return " ".join(w.capitalize() for w in str(v).split())
    if attr == "size":
        return f"Size {v}" if len(str(v)) <= 3 else str(v)
    return str(v)


# per-category order: (lead specs before the noun, trailing specs after a comma)
TEMPLATES = {
    "USB Flash Drives": (["capacity_gb"], ["color", "pack_count"]),
    "External SSDs": (["capacity_gb"], ["color", "dimensions_cm"]),
    "Headphones": ([], ["color"]),
    "Bluetooth Speakers": (["wattage_w"], ["color", "dimensions_cm"]),
    "Blenders": (["wattage_w"], ["volume_ml", "color"]),
    "Electric Kettles": (["volume_ml"], ["material", "wattage_w", "color"]),
    "Frying Pans": (["dimensions_cm", "material"], []),
    "Bed Sheets": (["size", "material"], ["color"]),
    "T-Shirts": (["material"], ["color", "size", "pack_count"]),
    "Running Shoes": ([], ["color", "size"]),
    "Notebooks": (["dimensions_cm"], ["color", "pack_count"]),
    "Dry Dog Food": ([], ["weight_kg"]),
}


def strip_promo(text: str) -> str:
    t = text
    for w in sorted(PROMO_WORDS, key=len, reverse=True):
        t = re.sub(re.escape(w), " ", t, flags=re.I)
    return re.sub(r"\s+", " ", t).strip(" -")


def smart_case(brand: str) -> str:
    if brand.isupper() and len(brand) > 3:
        return brand.title()
    return brand


def build_title(brand: str, leaf: str, values: dict, max_len: int = MAX_TITLE) -> str:
    """Brand + lead specs + canonical noun [+ ', ' trailing specs]; trailing specs are
    dropped from the end until the title fits `max_len`."""
    leaf_name = leaf.split(">")[-1].strip()
    lead, trail = TEMPLATES.get(leaf_name, ([], []))
    head = " ".join(x for x in [smart_case(strip_promo(brand))] +
                    [fmt_value(a, values.get(a)) for a in lead] + [CANONICAL_NOUN.get(leaf, leaf_name)] if x)
    tail = [fmt_value(a, values.get(a)) for a in trail]
    tail = [x for x in tail if x]
    while tail:
        t = head + ", " + ", ".join(tail)
        if len(t) <= max_len:
            return t
        tail.pop()
    if len(head) > max_len:
        head = head[: max_len - 1].rsplit(" ", 1)[0] + "…"
    return head


LABELS = {"capacity_gb": "Capacity", "volume_ml": "Capacity", "wattage_w": "Power",
          "weight_kg": "Net weight", "pack_count": "Pack size", "dimensions_cm": "Dimensions",
          "color": "Colour", "material": "Material", "size": "Size"}


def build_bullets(leaf: str, values: dict) -> list[str]:
    out = []
    for a, v in values.items():
        if a == "pack_count" and v == 1:
            text = "Pack size: single item"
        else:
            text = f"{LABELS[a]}: {fmt_value(a, v).replace('Size ', '').replace('Pack of ', '')}"
        out.append(text[:MAX_BULLET])
    return out[:MAX_BULLETS]
