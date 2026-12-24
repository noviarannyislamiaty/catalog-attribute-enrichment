from catalog_enrich.quality import completeness, reconcile, supplier_values

SSD = "Electronics > Storage > External SSDs"
FLASH = "Electronics > Storage > USB Flash Drives"


def test_conflict_title_vs_attribute():
    r = reconcile({"capacity_gb": 128.0}, {"capacity_gb": "title"}, {"capacity_gb": 64.0}, FLASH)
    assert r.conflicts == [{"attr": "capacity_gb", "text_value": 128.0, "supplier_value": 64.0}]
    assert r.values["capacity_gb"] == 128.0


def test_no_conflict_for_unit_rounding():
    sup = supplier_values({"attr_capacity_gb": "1 TB", "attr_color": "BLK"}, SSD)
    r = reconcile({"capacity_gb": 1000.0, "color": "black"}, {}, sup, SSD)
    assert r.conflicts == []


def test_prefer_supplier_policy():
    r = reconcile({"capacity_gb": 128.0}, {}, {"capacity_gb": 64.0}, FLASH, prefer="supplier")
    assert r.values["capacity_gb"] == 64.0 and r.origin["capacity_gb"] == "supplier"


def test_supplier_fills_gap_and_missing_required():
    r = reconcile({}, {}, {"capacity_gb": 512.0}, SSD)
    assert r.values == {"capacity_gb": 512.0}
    assert set(r.missing_required) == {"color", "dimensions_cm"}


def test_completeness_score():
    assert completeness({"capacity_gb": 1, "color": "black"}, FLASH) == 100.0
    assert completeness({"color": "black"}, SSD) == 33.3
    assert completeness({}, SSD) == 0.0


def test_conflict_detection_vs_ground_truth(enriched):
    from catalog_enrich.evaluate import conflict_scores
    e, tte = enriched
    s = conflict_scores(e, tte)
    assert s["true_conflicts"] > 10
    assert s["precision"] >= 0.9 and s["recall"] >= 0.9


def test_missing_detection_vs_ground_truth(enriched):
    from catalog_enrich.evaluate import missing_scores
    e, tte = enriched
    s = missing_scores(e, tte)
    assert s["recall"] >= 0.9 and s["precision"] >= 0.8


def test_enrichment_raises_completeness(enriched):
    e, _ = enriched
    assert e.completeness_after.mean() > e.completeness_before.mean() + 25
