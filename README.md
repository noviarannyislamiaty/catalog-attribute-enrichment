# Product Catalog Enrichment: Attributes & Taxonomy

A runnable pipeline that turns messy supplier product feeds into clean, complete, consistently
categorised catalog records. It was built for **Kestrel Lane Marketplace (fictional)**. Every client,
supplier, brand and product in this repo is invented, and all data is synthetic and generated in code.

![Data-quality dashboard](docs/quality_dashboard.png)

## Client problem

Kestrel Lane gets product feeds from five suppliers. Each one writes listings differently:

* **Mixed units:** `57.5 fl oz` vs `1.7L`, `11 lb` vs `5 kg`, `1TB` vs `1000GB`, `US 9` vs `EU 42`, `3.35 x 2.13 x 0.35 in`.
* **Partial or coded attribute columns:** `BLK`, a bare `1.5` meaning litres, empty cells.
* **Shouty, promotional titles:** `VANTREL 64 GB RED THUMB DRIVE BEST SELLER`.
* **Contradictions:** the title says 128 GB while the attribute column says 64 GB.
* **No category**, or a category the marketplace taxonomy doesn't use.

As a result, filters break, search facets are incomplete, and merchandisers fix records by hand.

## Solution

| Step | What it does | Module |
|---|---|---|
| 1. Taxonomy | TF-IDF (word 1-2 grams and char 3-5 grams) with logistic regression over 12 leaves of a **3-level taxonomy**. Decoding is top-down: it picks L1 by summed leaf probability, then L2 inside that L1, then the leaf. Every prediction is therefore a valid path. | `taxonomy.py` |
| 2. Attribute extraction | Regex and gazetteer rules for colour, size, material, capacity, volume, wattage, pack count, dimensions and weight. Only the attributes that apply to the predicted category are extracted. The title takes priority over the description. Labelled `Key: value.` sentences are read first, and accessory sentences ("bonus 600 ml cup", "5W adapter") are skipped. | `extract.py` |
| 3. Unit normalisation | Converts to canonical units: cm, ml, kg, GB (1 TB = 1000 GB) and W. Also handles US-to-EU shoe sizes, and plausibility rules for unit-less supplier cells (`1.5` for a kettle means litres). | `units.py` |
| 4. Optional LLM extractor | An adapter whose output is accepted only if it is valid JSON, matches a strict **JSON Schema** (enums, ranges, no extra keys), contains only attributes that apply to the category, and uses colour/material words that actually appear in the listing. Anything else is rejected and falls back to the rules, and the reason is logged. There is a deterministic `offline` backend for demos and tests, and an `anthropic` backend that only runs when an API key is set. | `llm.py` |
| 5. Reconciliation | Merges values from the text with the supplier's attribute columns. Differences within unit-rounding tolerance are **not** conflicts. Real disagreements are flagged, and the customer-facing text wins by default (configurable). Missing required attributes are listed for each category. | `quality.py` |
| 6. Titles & bullets | Category templates such as `Brand + lead specs + canonical noun, trailing specs`. Promo words and all-caps are removed. Titles are capped at 120 characters by dropping trailing specs, and there are at most 5 bullets of 100 characters or less. | `titles.py` |
| 7. Scoring & export | Completeness per SKU and per supplier (before vs after), a review queue, CSV and Excel export (4 sheets), and two dashboard PNGs. | `pipeline.py`, `dashboard.py` |
| 8. API (optional) | FastAPI endpoint `POST /enrich` that enriches a single record. | `api.py` |

### Architecture

```mermaid
flowchart LR
    A[Supplier feed CSV<br/>title, description, attr_* columns] --> B[Taxonomy classifier<br/>TF-IDF + LogReg, top-down decode]
    B --> C{Extractor}
    C -->|default| D[Rules: regex + gazetteer<br/>+ unit normalisation]
    C -->|optional| E[LLM adapter] --> F[JSON-schema + grounding check]
    F -->|reject| D
    A --> G[Parse supplier attribute columns]
    D --> H[Reconcile: conflicts, missing required]
    F -->|accept| H
    G --> H
    H --> I[Standard title + bullets]
    H --> J[Completeness per SKU / supplier]
    I --> K[enriched_feed.csv / .xlsx<br/>review_queue sheet]
    J --> L[quality_dashboard.png<br/>missing_attributes_heatmap.png]
```

## How to run

```bash
python3 -m pip install -r requirements.txt
python3 -m catalog_enrich demo            # generate 2,000 SKUs, train on 70%, enrich the held-out 30%
python3 -m pytest -q                      # 77 tests
python3 -m catalog_enrich generate --n 500 --data data
python3 -m catalog_enrich enrich data/supplier_feed.csv --out outputs/enriched_custom.csv
python3 -m pip install uvicorn && python3 -m catalog_enrich serve   # optional API on 127.0.0.1:8000
```

The demo writes the following files:

* `data/`: `supplier_feed.csv` and `ground_truth.csv`
* `outputs/`: `enriched_feed.csv`, `enriched_feed.xlsx` (enriched / supplier_scorecard / extraction_metrics / review_queue), `metrics.json`, `title_before_after_sample.csv`, and the two PNGs (also copied to `docs/`)

## Measured results (demo run, seed 7)

The data has 2,000 synthetic SKUs: 1,400 are used to train the classifier, and **600 held-out SKUs** are scored against the generated ground truth.

| Metric | Result |
|---|---|
| Taxonomy leaf accuracy / macro-F1 | 0.992 / 0.991 |
| Invalid category paths: top-down decode vs flat per-level baseline | **0 vs 6** (the flat baseline's leaf macro-F1 is 0.993, slightly higher, but 6 of its predictions are paths that don't exist) |
| Attribute extraction, micro precision / recall | 1.000 / 0.995 |
| Conflict detection precision / recall (56 injected conflicts) | 1.000 / 1.000 |
| Missing-required-attribute detection precision / recall | 0.905 / 0.992 |
| Average required-attribute completeness | **49.4% to 90.3%** |
| SKUs fully complete | 25.8% to 80.8% |
| SKUs routed to human review (conflict, missing attribute or low confidence) | 28.3% |
| Longest generated title | 68 characters (limit 120) |

Completeness per supplier (before, from the supplier attribute columns alone, to after enrichment):

| Supplier (fictional) | Before | After | SKUs with a conflict |
|---|---|---|---|
| Marigold Supply (sparse titles) | 25.4% | 71.3% | 3.9% |
| Copperfield Direct (all-caps + promo) | 37.7% | 95.4% | 7.7% |
| Bayline Imports (imperial units) | 52.9% | 94.6% | 10.2% |
| Larkspur Trading (colour codes) | 60.0% | 95.2% | 18.4% |
| Northgate Wholesale (clean) | 72.0% | 96.8% | 4.1% |

![Missing attributes heatmap](docs/missing_attributes_heatmap.png)

Example rewrites (from `outputs/title_before_after_sample.csv`):

| Supplier title | Standardised title |
|---|---|
| `VANTREL BLACK RUNNING SHOES FREE SHIPPING` | `Vantrel Running Shoes, Black, EU 42` |
| `NIMBREL EVERYDAY 14.8 X 10.5 CM 10 PCS RULED NOTEBOOK BEST SELLER` | `Nimbrel 14.8 x 10.5 cm Notebook, Pack of 10` |
| `Orrin & Pike Portable Cast Iron` | `Orrin & Pike 28 cm Cast Iron Frying Pan` |

## Honest notes: what is tested and what is not

**Tested (77 pytest tests, all passing):**

* Unit conversion: storage, volume (including fl oz), power (including kW), mass (lb, and fl oz is never read as mass), inch/cm, dimensions, shoe sizes, and tolerant comparison.
* Extraction rules: synonyms, longest-match colours, supplier colour codes, size formats, pack-count formats, title priority, accessory distractors, and category gating.
* Extraction precision and recall against ground truth on a held-out split (thresholds asserted).
* Taxonomy: held-out macro-F1 of at least 0.95, every prediction a valid 3-level path, and unknown labels rejected.
* Conflict detection: a real conflict is flagged, unit-rounding is not, and precision/recall are measured against injected conflicts. Missing-attribute detection and completeness scoring are also covered.
* Title rules: length limit (trailing specs dropped first), promo and all-caps removal, and bullet count and length limits.
* **The LLM schema validation rejects bad output:** non-JSON, extra keys, wrong types, out-of-range values, unknown enum values, attributes that don't apply to the category, and ungrounded colours. It accepts fenced JSON, falls back to rules, and keeps counters.
* End-to-end demo writes every output file, the CLI works, and the FastAPI endpoint works (via TestClient).

**Not tested / limitations:**

* **The real LLM path (`backend="anthropic"`) is never called.** The tests contain no API key and make no network calls. Only its "no key, fall back to rules" branch is exercised. The `offline` backend replays the rule output, so the demo's "LLM" numbers equal the rule numbers. They show that the validation path works, not that an LLM is accurate.
* **The data is synthetic, and the same author wrote both the generator and the rules.** The near-perfect extraction precision reflects that. On real supplier feeds, expect lower numbers until the gazetteers are tuned on a labelled sample. Some long-tail spellings are left unhandled on purpose (`128 Gig`, `Onyx`/`Ink`/`Charcoal` as colours, `5000 grams`) to show where an LLM or a gazetteer update would help.
* The taxonomy has 12 leaves. A production taxonomy has thousands, which needs more data per class and probably a hierarchical or embedding model.
* No images, no multilingual text, and no deduplication or matching of SKUs across suppliers.
* `serve` (uvicorn) is not run in the tests. The app itself is tested with FastAPI's TestClient.

## Project layout

```
catalog_enrich/   schema, units, gazetteer, data (generator), extract, llm, taxonomy,
                  quality, titles, pipeline, evaluate, dashboard, api, __main__ (CLI)
tests/            77 tests
data/             generated feed + ground truth
outputs/, docs/   demo outputs and PNGs
```
