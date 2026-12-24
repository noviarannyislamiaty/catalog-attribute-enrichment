import os
import sys
import warnings

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore", category=FutureWarning)


@pytest.fixture(scope="session")
def split():
    from catalog_enrich.__main__ import _train_test
    from catalog_enrich.data import generate
    from catalog_enrich.taxonomy import TaxonomyClassifier, clean_text
    g = generate(1000, seed=11)
    ftr, ttr, fte, tte = _train_test(g.feed, g.truth, seed=11)
    clf = TaxonomyClassifier().fit([clean_text(a, b) for a, b in zip(ftr.title, ftr.description)], list(ttr.leaf))
    return {"gen": g, "ftr": ftr, "ttr": ttr, "fte": fte, "tte": tte, "clf": clf}


@pytest.fixture(scope="session")
def enriched(split):
    from catalog_enrich.pipeline import enrich_feed
    e = enrich_feed(split["fte"], split["clf"])
    tte = split["tte"].set_index("sku").loc[e.sku].reset_index()
    return e, tte
