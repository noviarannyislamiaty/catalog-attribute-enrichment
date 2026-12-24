import json
import os

from fastapi.testclient import TestClient

from catalog_enrich.pipeline import enrich_record, guess_brand, supplier_scorecard


def test_enrich_record_example(split):
    row = {"sku": "X1", "supplier": "Demo", "title": "VANTREL 128GB SILVER USB STICK - HOT SALE!!!",
           "description": "Plug and play.", "attr_capacity_gb": "64 GB", "attr_color": "SLV"}
    r = enrich_record(row, split["clf"])
    assert r["category_l3"] == "USB Flash Drives"
    assert r["capacity_gb"] == 128.0 and r["n_conflicts"] == 1
    assert r["std_title"] == "Vantrel 128 GB USB Flash Drive, Silver"
    assert r["needs_review"] and r["completeness_before"] == 100.0


def test_guess_brand():
    assert guess_brand("ORRIN & PIKE 2L KETTLE") == "Orrin & Pike"
    assert guess_brand("Unknownco Kettle") == "Unknownco"


def test_scorecard(enriched):
    e, _ = enriched
    sc = supplier_scorecard(e)
    assert len(sc) == 5 and (sc.completeness_after >= sc.completeness_before).all()


def test_ground_truth_has_conflicts_and_missing(split):
    t = split["gen"].truth
    assert t.conflicts.apply(lambda s: len(json.loads(s))).sum() > 0
    assert t.missing_required.apply(lambda s: len(json.loads(s))).sum() > 0


def test_generator_is_deterministic():
    from catalog_enrich.data import generate
    assert generate(50, 3).feed.equals(generate(50, 3).feed)


def test_demo_writes_outputs(tmp_path):
    from catalog_enrich.__main__ import demo
    m = demo(n=500, seed=5, out=str(tmp_path / "out"), data_dir=str(tmp_path / "data"))
    for f in ["enriched_feed.csv", "enriched_feed.xlsx", "quality_dashboard.png",
              "missing_attributes_heatmap.png", "metrics.json", "supplier_scorecard.csv"]:
        assert os.path.getsize(tmp_path / "out" / f) > 0
    assert m["taxonomy"]["invalid_paths_ours"] == 0
    assert m["completeness_after"] > m["completeness_before"]
    assert m["llm_offline_stats"]["accepted"] == m["n_test"]


def test_cli_generate(tmp_path):
    from catalog_enrich.__main__ import main
    assert main(["generate", "--n", "40", "--data", str(tmp_path)]) == 0
    assert (tmp_path / "supplier_feed.csv").exists()


def test_api_endpoint():
    from catalog_enrich.api import create_app
    c = TestClient(create_app(n_train=600))
    assert c.get("/health").json() == {"status": "ok"}
    r = c.post("/enrich", json={"sku": "A1", "title": "Halverd 1.7L 2200W Stainless Steel Electric Kettle"})
    body = r.json()
    assert r.status_code == 200
    assert body["category_l3"] == "Electric Kettles" and body["volume_ml"] == 1700.0
    assert body["missing_required"] == ""
