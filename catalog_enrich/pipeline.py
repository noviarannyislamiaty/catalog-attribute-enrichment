"""End-to-end enrichment of a supplier feed."""
from __future__ import annotations

import json

import pandas as pd

from .extract import extract_text
from .llm import LLMExtractor
from .quality import completeness, reconcile, supplier_values
from .schema import ATTRIBUTES, split_path
from .taxonomy import TaxonomyClassifier, clean_text
from .titles import build_bullets, build_title


def _jsonable(v):
    return list(v) if isinstance(v, tuple) else v


def guess_brand(title: str) -> str:
    from .data import BRANDS  # known-brand list of the marketplace (all fictional)
    low = title.lower()
    for b in sorted(BRANDS, key=len, reverse=True):
        if b.lower() in low:
            return b
    return title.split()[0].title() if title.split() else ""


def enrich_record(row: dict, clf: TaxonomyClassifier, llm: LLMExtractor | None = None,
                  pred: dict | None = None) -> dict:
    title, desc = row.get("title", "") or "", row.get("description", "") or ""
    pred = pred or clf.predict([clean_text(title, desc)])[0]
    leaf = pred["leaf"]
    if llm is not None:
        vals, origin = llm.extract(title, desc, leaf)
        src = {a: origin for a in vals}
    else:
        ex = extract_text(title, desc, leaf)
        vals, src = ex.values, ex.source
    sup = supplier_values(row, leaf)
    rec = reconcile(vals, src, sup, leaf)
    l1, l2, l3 = split_path(leaf)
    brand = guess_brand(title)
    return {
        "sku": row.get("sku"), "supplier": row.get("supplier"),
        "category_l1": l1, "category_l2": l2, "category_l3": l3, "category_path": leaf,
        "category_confidence": round(pred["confidence"], 3),
        "brand": brand,
        "std_title": build_title(brand, leaf, rec.values),
        "bullets": " | ".join(build_bullets(leaf, rec.values)),
        **{a: _jsonable(rec.values.get(a)) for a in ATTRIBUTES},
        "completeness_before": completeness(sup, leaf),
        "completeness_after": completeness(rec.values, leaf),
        "missing_required": ",".join(rec.missing_required),
        "conflicts": json.dumps([{k: _jsonable(v) for k, v in c.items()} for c in rec.conflicts]),
        "n_conflicts": len(rec.conflicts),
        "value_origin": json.dumps(rec.origin),
        "needs_review": bool(rec.conflicts or rec.missing_required or pred["confidence"] < 0.6),
    }


def enrich_feed(feed: pd.DataFrame, clf: TaxonomyClassifier, llm: LLMExtractor | None = None) -> pd.DataFrame:
    records = feed.to_dict("records")
    preds = clf.predict([clean_text(r["title"], r["description"]) for r in records])
    return pd.DataFrame([enrich_record(r, clf, llm, p) for r, p in zip(records, preds)])


def supplier_scorecard(enriched: pd.DataFrame) -> pd.DataFrame:
    g = enriched.groupby("supplier")
    return pd.DataFrame({
        "skus": g.size(),
        "completeness_before": g["completeness_before"].mean().round(1),
        "completeness_after": g["completeness_after"].mean().round(1),
        "conflict_rate_pct": (g["n_conflicts"].apply(lambda s: (s > 0).mean()) * 100).round(1),
        "needs_review_pct": (g["needs_review"].mean() * 100).round(1),
    }).reset_index().sort_values("completeness_before")
