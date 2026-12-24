from catalog_enrich.titles import MAX_BULLET, MAX_BULLETS, MAX_TITLE, build_bullets, build_title, fmt_value, strip_promo

TEE = "Apparel > Tops > T-Shirts"
KETTLE = "Home & Kitchen > Kitchen Appliances > Electric Kettles"


def test_title_structure():
    t = build_title("Quillon", KETTLE, {"volume_ml": 1700.0, "material": "stainless steel", "wattage_w": 2200.0})
    assert t == "Quillon 1.7 L Electric Kettle, Stainless Steel, 2200 W"


def test_title_length_limit_drops_trailing_specs():
    vals = {"material": "cotton", "color": "navy", "size": "XL", "pack_count": 5}
    t = build_title("Quillon", TEE, vals, max_len=40)
    assert len(t) <= 40 and t.startswith("Quillon Cotton Crew Neck T-Shirt")


def test_overlong_head_truncated():
    t = build_title("X" * 200, TEE, {}, max_len=50)
    assert len(t) <= 50 and t.endswith("…")


def test_promo_and_shouting_removed():
    t = build_title("HALVERD", TEE, {"color": "red"})
    assert t.startswith("Halverd ")
    assert strip_promo("NICE DRIVE - HOT SALE!!!") == "NICE DRIVE"


def test_titles_from_pipeline_obey_limit(enriched):
    e, _ = enriched
    assert e.std_title.str.len().max() <= MAX_TITLE
    assert not e.std_title.str.contains("!!!").any()
    assert not e.std_title.apply(lambda s: s.isupper()).any()


def test_bullets_limits():
    vals = {a: v for a, v in [("color", "black"), ("material", "cotton"), ("size", "M"), ("pack_count", 3),
                               ("dimensions_cm", (21.0, 14.8)), ("weight_kg", 2)]}
    b = build_bullets(TEE, vals)
    assert len(b) <= MAX_BULLETS and all(len(x) <= MAX_BULLET for x in b)
    assert b[0] == "Colour: Black"


def test_value_formatting():
    assert fmt_value("capacity_gb", 2000) == "2 TB"
    assert fmt_value("volume_ml", 600) == "600 ml"
    assert fmt_value("dimensions_cm", (28.0,)) == "28 cm"
    assert fmt_value("pack_count", 1) == ""
