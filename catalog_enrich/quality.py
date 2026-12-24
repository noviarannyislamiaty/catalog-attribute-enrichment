"""Reconciliation of text vs supplier attributes, conflicts, missing attributes, completeness."""
from __future__ import annotations

from dataclasses import dataclass, field

from .extract import parse_column
from .schema import ATTRIBUTES, applicable_attributes, required_attributes
from .units import close


@dataclass
class Reconciled:
    values: dict = field(default_factory=dict)
    origin: dict = field(default_factory=dict)       # attr -> title|description|supplier
    conflicts: list = field(default_factory=list)     # dicts: attr, text_value, supplier_value
    missing_required: list = field(default_factory=list)


def supplier_values(row: dict, leaf: str | None) -> dict:
    out = {}
    for a in ATTRIBUTES:
        v = parse_column(a, row.get(f"attr_{a}"), leaf)
        if v is not None:
            out[a] = v
    return out


def reconcile(text_vals: dict, text_src: dict, sup_vals: dict, leaf: str,
              prefer: str = "text") -> Reconciled:
    """Merge text-extracted and supplier-declared values for the applicable attributes.

    If both exist and disagree beyond unit-rounding tolerance, a conflict is recorded and
    the `prefer` side wins (default: the customer-facing text, which is what shoppers read).
    """
    r = Reconciled()
    for a in applicable_attributes(leaf):
        tv, sv = text_vals.get(a), sup_vals.get(a)
        if tv is not None and sv is not None and not close(tv, sv):
            r.conflicts.append({"attr": a, "text_value": tv, "supplier_value": sv})
            r.values[a] = tv if prefer == "text" else sv
            r.origin[a] = text_src.get(a, "text") if prefer == "text" else "supplier"
        elif tv is not None:
            r.values[a], r.origin[a] = tv, text_src.get(a, "text")
        elif sv is not None:
            r.values[a], r.origin[a] = sv, "supplier"
    r.missing_required = [a for a in required_attributes(leaf) if a not in r.values]
    return r


def completeness(values: dict, leaf: str) -> float:
    req = required_attributes(leaf)
    if not req:
        return 100.0
    return round(100.0 * sum(a in values for a in req) / len(req), 1)
