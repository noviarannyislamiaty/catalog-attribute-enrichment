"""CLI: python -m catalog_enrich demo|generate|enrich|serve"""
from __future__ import annotations

import argparse
import json
import os
import sys

import pandas as pd


def _train_test(feed, truth, test_frac=0.3, seed=7):
    from sklearn.model_selection import train_test_split
    tr, te = train_test_split(truth["sku"], test_size=test_frac, random_state=seed, stratify=truth["leaf"])
    return (feed[feed.sku.isin(tr)], truth[truth.sku.isin(tr)], feed[feed.sku.isin(te)], truth[truth.sku.isin(te)])


def demo(n: int = 2000, seed: int = 7, out: str = "outputs", data_dir: str = "data") -> dict:
    from .dashboard import missing_heatmap, quality_dashboard
    from .data import generate
    from .evaluate import (conflict_scores, extraction_scores, micro_extraction, missing_scores,
                           taxonomy_scores)
    from .llm import LLMExtractor
    from .pipeline import enrich_feed, supplier_scorecard
    from .taxonomy import FlatPerLevel, TaxonomyClassifier, clean_text, is_consistent

    os.makedirs(out, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)
    g = generate(n, seed)
    g.feed.to_csv(f"{data_dir}/supplier_feed.csv", index=False)
    g.truth.to_csv(f"{data_dir}/ground_truth.csv", index=False)
    ftr, ttr, fte, tte = _train_test(g.feed, g.truth, seed=seed)
    Xtr = [clean_text(a, b) for a, b in zip(ftr.title, ftr.description)]
    Xte = [clean_text(a, b) for a, b in zip(fte.title, fte.description)]
    clf = TaxonomyClassifier().fit(Xtr, list(ttr.leaf))
    flat = FlatPerLevel().fit(Xtr, list(ttr.leaf))
    flat_preds = flat.predict(Xte)

    enriched = enrich_feed(fte, clf)
    tte = tte.set_index("sku").loc[enriched.sku].reset_index()
    tax = taxonomy_scores(list(enriched.category_path), list(tte.leaf))
    tax["invalid_paths_ours"] = int(sum(not is_consistent({"leaf": p, "l1": a, "l2": f"{a} > {b}"})
                                        for p, a, b in zip(enriched.category_path, enriched.category_l1, enriched.category_l2)))
    tax["invalid_paths_flat"] = int(sum(not is_consistent(p) for p in flat_preds))
    tax["flat_leaf_macro_f1"] = taxonomy_scores([p["leaf"] for p in flat_preds], list(tte.leaf))["leaf_macro_f1"]

    llm = LLMExtractor(backend="offline")
    enriched_llm = enrich_feed(fte, clf, llm=llm)

    extraction = extraction_scores(enriched, tte)
    sc = supplier_scorecard(enriched)
    metrics = {
        "n_total": n, "n_train": len(ftr), "n_test": len(fte),
        "taxonomy": tax,
        "extraction_micro": micro_extraction(enriched, tte),
        "extraction_micro_llm_offline": micro_extraction(enriched_llm, tte),
        "llm_offline_stats": {k: v for k, v in llm.stats.items() if k != "reasons"},
        "conflicts": conflict_scores(enriched, tte),
        "missing": missing_scores(enriched, tte),
        "completeness_before": round(enriched.completeness_before.mean(), 1),
        "completeness_after": round(enriched.completeness_after.mean(), 1),
        "fully_complete_before_pct": round(100 * (enriched.completeness_before == 100).mean(), 1),
        "fully_complete_after_pct": round(100 * (enriched.completeness_after == 100).mean(), 1),
        "needs_review_pct": round(100 * enriched.needs_review.mean(), 1),
        "max_title_len": int(enriched.std_title.str.len().max()),
    }
    enriched.to_csv(f"{out}/enriched_feed.csv", index=False)
    with pd.ExcelWriter(f"{out}/enriched_feed.xlsx") as xw:
        enriched.to_excel(xw, sheet_name="enriched", index=False)
        sc.to_excel(xw, sheet_name="supplier_scorecard", index=False)
        extraction.to_excel(xw, sheet_name="extraction_metrics", index=False)
        enriched[enriched.needs_review].to_excel(xw, sheet_name="review_queue", index=False)
    sc.to_csv(f"{out}/supplier_scorecard.csv", index=False)
    extraction.to_csv(f"{out}/extraction_metrics.csv", index=False)
    with open(f"{out}/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    quality_dashboard(enriched, sc, extraction, metrics, f"{out}/quality_dashboard.png")
    missing_heatmap(enriched, f"{out}/missing_attributes_heatmap.png")
    before_after = fte.merge(enriched[["sku", "std_title", "bullets", "category_path"]], on="sku").head(12)
    before_after[["sku", "supplier", "title", "std_title", "bullets", "category_path"]].to_csv(
        f"{out}/title_before_after_sample.csv", index=False)
    return metrics


def main(argv=None):
    ap = argparse.ArgumentParser(prog="catalog_enrich")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="generate data, train, enrich held-out feed, write outputs")
    d.add_argument("--n", type=int, default=2000)
    d.add_argument("--seed", type=int, default=7)
    d.add_argument("--out", default="outputs")
    d.add_argument("--data", default="data")
    gsub = sub.add_parser("generate", help="write a synthetic supplier feed + ground truth")
    gsub.add_argument("--n", type=int, default=2000)
    gsub.add_argument("--seed", type=int, default=7)
    gsub.add_argument("--data", default="data")
    e = sub.add_parser("enrich", help="enrich a feed CSV (classifier trained on synthetic history)")
    e.add_argument("feed")
    e.add_argument("--out", default="outputs/enriched_custom.csv")
    s = sub.add_parser("serve", help="run the FastAPI service (needs uvicorn)")
    s.add_argument("--port", type=int, default=8000)
    a = ap.parse_args(argv)

    if a.cmd == "demo":
        m = demo(a.n, a.seed, a.out, a.data)
        print(json.dumps(m, indent=2))
    elif a.cmd == "generate":
        from .data import generate
        os.makedirs(a.data, exist_ok=True)
        g = generate(a.n, a.seed)
        g.feed.to_csv(f"{a.data}/supplier_feed.csv", index=False)
        g.truth.to_csv(f"{a.data}/ground_truth.csv", index=False)
        print(f"wrote {len(g.feed)} rows to {a.data}/")
    elif a.cmd == "enrich":
        from .data import generate
        from .pipeline import enrich_feed
        from .taxonomy import TaxonomyClassifier, clean_text
        g = generate(2000, 7)
        clf = TaxonomyClassifier().fit([clean_text(t, d) for t, d in zip(g.feed.title, g.feed.description)], list(g.truth.leaf))
        feed = pd.read_csv(a.feed, dtype=str).fillna("")
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        enrich_feed(feed, clf).to_csv(a.out, index=False)
        print(f"wrote {a.out}")
    elif a.cmd == "serve":  # pragma: no cover
        import uvicorn
        from .api import create_app
        uvicorn.run(create_app(), host="127.0.0.1", port=a.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
