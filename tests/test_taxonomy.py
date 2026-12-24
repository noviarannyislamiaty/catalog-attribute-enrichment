import pytest

from catalog_enrich.schema import LEAVES, TAXONOMY, applicable_attributes, level1, level2, split_path
from catalog_enrich.taxonomy import FlatPerLevel, TaxonomyClassifier, clean_text, is_consistent


def test_taxonomy_is_three_levels():
    assert all(len(split_path(l)) == 3 for l in LEAVES)
    with pytest.raises(ValueError):
        split_path("A > B")


def test_required_subset_of_applicable():
    for leaf, req in TAXONOMY.items():
        assert set(req) <= set(applicable_attributes(leaf))


def test_clean_text_strips_promo():
    assert "hot sale" not in clean_text("DRIVE - HOT SALE!!!")


def test_heldout_macro_f1(split, enriched):
    from catalog_enrich.evaluate import taxonomy_scores
    e, tte = enriched
    s = taxonomy_scores(list(e.category_path), list(tte.leaf))
    assert s["leaf_macro_f1"] >= 0.95
    assert s["l1_macro_f1"] >= s["leaf_macro_f1"] - 1e-9


def test_predictions_always_valid_paths(split):
    texts = [clean_text(a, b) for a, b in zip(split["fte"].title, split["fte"].description)]
    for p in split["clf"].predict(texts):
        assert is_consistent(p)
        assert p["l1"] == level1(p["leaf"]) and p["l2"] == level2(p["leaf"])
        assert 0 <= p["confidence"] <= 1


def test_is_consistent_detects_invalid_path():
    assert not is_consistent({"leaf": LEAVES[0], "l1": "Office", "l2": "Office > Paper"})


def test_flat_baseline_runs(split):
    texts = [clean_text(a, b) for a, b in zip(split["ftr"].title, split["ftr"].description)][:300]
    flat = FlatPerLevel().fit(texts, list(split["ttr"].leaf)[:300])
    preds = flat.predict(texts[:20])
    assert len(preds) == 20 and set(preds[0]) == {"l1", "l2", "leaf"}


def test_unknown_label_rejected():
    with pytest.raises(ValueError):
        TaxonomyClassifier().fit(["a", "b"], ["Nope > Nope > Nope", LEAVES[0]])
