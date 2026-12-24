"""Taxonomy definition and per-category attribute requirements."""
from __future__ import annotations

ATTRIBUTES = [
    "color", "size", "material", "capacity_gb", "volume_ml", "wattage_w",
    "pack_count", "dimensions_cm", "weight_kg",
]

# leaf path -> required attributes (all others optional / not applicable)
TAXONOMY: dict[str, list[str]] = {
    "Electronics > Storage > USB Flash Drives": ["capacity_gb", "color"],
    "Electronics > Storage > External SSDs": ["capacity_gb", "color", "dimensions_cm"],
    "Electronics > Audio > Headphones": ["color"],
    "Electronics > Audio > Bluetooth Speakers": ["color", "wattage_w", "dimensions_cm"],
    "Home & Kitchen > Kitchen Appliances > Blenders": ["volume_ml", "wattage_w", "color"],
    "Home & Kitchen > Kitchen Appliances > Electric Kettles": ["volume_ml", "wattage_w", "material"],
    "Home & Kitchen > Cookware > Frying Pans": ["dimensions_cm", "material"],
    "Home & Kitchen > Bedding > Bed Sheets": ["size", "material", "color"],
    "Apparel > Tops > T-Shirts": ["size", "color", "material"],
    "Apparel > Footwear > Running Shoes": ["size", "color"],
    "Office > Paper > Notebooks": ["pack_count", "dimensions_cm"],
    "Pet Supplies > Dog > Dry Dog Food": ["weight_kg"],
}

LEAVES = sorted(TAXONOMY)


def split_path(leaf: str) -> tuple[str, str, str]:
    parts = [p.strip() for p in leaf.split(">")]
    if len(parts) != 3:
        raise ValueError(f"not a 3-level path: {leaf}")
    return parts[0], parts[1], parts[2]


def level1(leaf: str) -> str:
    return split_path(leaf)[0]


def level2(leaf: str) -> str:
    a, b, _ = split_path(leaf)
    return f"{a} > {b}"


def required_attributes(leaf: str) -> list[str]:
    return list(TAXONOMY.get(leaf, []))

# optional (applicable but not required) attributes per leaf
OPTIONAL: dict[str, list[str]] = {
    "Electronics > Storage > USB Flash Drives": ["pack_count"],
    "Electronics > Storage > External SSDs": [],
    "Electronics > Audio > Headphones": [],
    "Electronics > Audio > Bluetooth Speakers": [],
    "Home & Kitchen > Kitchen Appliances > Blenders": [],
    "Home & Kitchen > Kitchen Appliances > Electric Kettles": ["color"],
    "Home & Kitchen > Cookware > Frying Pans": [],
    "Home & Kitchen > Bedding > Bed Sheets": [],
    "Apparel > Tops > T-Shirts": ["pack_count"],
    "Apparel > Footwear > Running Shoes": [],
    "Office > Paper > Notebooks": ["color"],
    "Pet Supplies > Dog > Dry Dog Food": [],
}

# canonical noun used in generated titles
CANONICAL_NOUN = {
    "Electronics > Storage > USB Flash Drives": "USB Flash Drive",
    "Electronics > Storage > External SSDs": "Portable External SSD",
    "Electronics > Audio > Headphones": "Wireless Headphones",
    "Electronics > Audio > Bluetooth Speakers": "Bluetooth Speaker",
    "Home & Kitchen > Kitchen Appliances > Blenders": "Countertop Blender",
    "Home & Kitchen > Kitchen Appliances > Electric Kettles": "Electric Kettle",
    "Home & Kitchen > Cookware > Frying Pans": "Frying Pan",
    "Home & Kitchen > Bedding > Bed Sheets": "Bed Sheet Set",
    "Apparel > Tops > T-Shirts": "Crew Neck T-Shirt",
    "Apparel > Footwear > Running Shoes": "Running Shoes",
    "Office > Paper > Notebooks": "Notebook",
    "Pet Supplies > Dog > Dry Dog Food": "Dry Dog Food",
}


def applicable_attributes(leaf: str) -> list[str]:
    return required_attributes(leaf) + [a for a in OPTIONAL.get(leaf, [])
                                        if a not in TAXONOMY.get(leaf, [])]
