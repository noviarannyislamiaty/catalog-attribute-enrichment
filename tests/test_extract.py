from catalog_enrich.extract import extract_color, extract_pack, extract_size, extract_text, parse_column

TEE = "Apparel > Tops > T-Shirts"
SHOE = "Apparel > Footwear > Running Shoes"
BED = "Home & Kitchen > Bedding > Bed Sheets"
BLENDER = "Home & Kitchen > Kitchen Appliances > Blenders"
PAN = "Home & Kitchen > Cookware > Frying Pans"


def test_color_longest_match_and_synonyms():
    assert extract_color("Midnight Blue tee") == "navy"
    assert extract_color("Charcoal Gray sheets") == "grey"
    assert extract_color("no colour here") is None


def test_color_codes_only_in_structured_columns():
    assert extract_color("BLK") is None
    assert parse_column("color", "BLK", None) == "black"


def test_apparel_sizes():
    assert extract_size("Tee Size M", TEE) == "M"
    assert extract_size("Crew tee (XL)", TEE) == "XL"
    assert extract_size("Tee X-Large", TEE) == "XL"
    assert extract_size("Polyester 2XL T-Shirt", TEE) == "XXL"


def test_shoe_size_us_converted_to_eu():
    assert extract_size("Trainers US 9", SHOE) == "EU 42"
    assert extract_size("Trainers Size 41 EU", SHOE) == "EU 41"


def test_bed_size():
    assert extract_size("Queen Size Sheet Set", BED) == "Queen"


def test_pack_count_variants():
    assert extract_pack("Pack of 3") == 3
    assert extract_pack("5-Pack tees") == 5
    assert extract_pack("Set of 2") == 2
    assert extract_pack("10 pcs") == 10
    assert extract_pack("Single notebook") == 1


def test_title_beats_description():
    ex = extract_text("Brand 1000W 2L Blender", "Wattage: 600W.", BLENDER)
    assert ex.values["wattage_w"] == 1000 and ex.source["wattage_w"] == "title"


def test_accessory_sentence_is_ignored():
    ex = extract_text("Brand Blender", "Bonus 600 ml to-go cup included. Volume: 1.5 L.", BLENDER)
    assert ex.values["volume_ml"] == 1500


def test_only_applicable_attributes_extracted():
    ex = extract_text("Brand 1200W Blender", "Six stainless steel blades.", BLENDER)
    assert "material" not in ex.values


def test_pan_diameter_from_single_length():
    assert extract_text("Brand 11.8 inch Skillet", "", PAN).values["dimensions_cm"] == (30.0,)


def test_bare_numbers_in_columns_get_plausible_units():
    assert parse_column("volume_ml", "1.5", None) == 1500
    assert parse_column("capacity_gb", "2", None) == 2000
    assert parse_column("capacity_gb", "128", None) == 128
    assert parse_column("wattage_w", "1200", None) == 1200
    assert parse_column("size", "M", TEE) == "M"
    assert parse_column("color", "", None) is None


def test_extraction_precision_recall_vs_ground_truth(enriched):
    from catalog_enrich.evaluate import extraction_scores, micro_extraction
    e, tte = enriched
    m = micro_extraction(e, tte)
    assert m["precision"] >= 0.97 and m["recall"] >= 0.95
    per = extraction_scores(e, tte)
    assert (per[per.support >= 20].f1 >= 0.9).all()
